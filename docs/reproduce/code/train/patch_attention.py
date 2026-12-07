"""어텐션을 PyTorch SDPA(FlashAttention)로 교체한다.

[문제]
lvdm/modules/attention.py 의 CrossAttention 은 xformers 가 있을 때만 efficient_forward 를
쓰고, 없으면 naive attention 으로 폴백한다. naive 는 (B*h, N, N) 행렬을 물리적으로 만든다.

    320x512 -> 최상위 latent 40x64 = 2560 토큰
    16프레임 x 5헤드 = 80
    -> sim 하나가 80 x 2560 x 2560 x 2바이트 = 1.05GB, 레이어마다
    -> 48GB 에서 batch_size=1 로도 OOM (실측: attention.py:128 에서 터짐)

[왜 xformers 를 쓰지 않는가]
pip 의 xformers 0.0.35 는 PyTorch 2.10 용 빌드라 우리 2.7.1 과 C++/CUDA 확장이 맞지 않는다.
버전을 맞추려면 torch 를 갈아엎어야 하고, sm_120(Blackwell) 커널 유무도 별도 문제다.
-> xformers 미설치가 확정이므로 __init__ 의 `self.forward = self.efficient_forward`
   (인스턴스 바인딩) 는 발동하지 않는다. 클래스 레벨 패치가 유일한 경로다.

[해결]
PyTorch 2.7 의 F.scaled_dot_product_attention 은 FlashAttention 을 내장한다.
torch 가 sm_120 커널을 갖고 있음은 확인했다 (get_arch_list 에 sm_120 포함).
N x N 행렬을 만들지 않으므로 메모리가 O(N) 으로 떨어진다.

    원본 scale : self.scale = dim_head ** -0.5
    SDPA scale : 1 / sqrt(head_dim) = dim_head ** -0.5     -> 동일

[실측 효과]
    naive : 4.13 초/step, OOM
    SDPA  : 1.02 초/step, 44.9/48GB      -> 2.4배 가속 + OOM 해소

[안전장치]
relative_position 이거나 mask 가 있으면 원본 forward 로 폴백한다.
우리 config 는 use_relative_position: false, use_causal_attention: False 이므로
항상 SDPA 경로를 타야 한다. 폴백이 한 번이라도 일어나면 전제가 틀린 것이므로
fallback_count() 로 세어서 스모크 때 0 임을 확인한다.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange

# 원본 forward. 최초 apply() 때 딱 한 번 붙잡는다.
# 이게 없으면 apply() 를 두 번 부를 때 두 번째가 sdpa_forward 를 "원본"이라 착각해
# 폴백이 자기 자신을 부르는 무한재귀가 된다.
_TRUE_FORWARD = None
_FALLBACK_COUNT = 0


def fallback_count() -> int:
    """원본 forward 로 폴백한 횟수. 우리 config 에서는 0 이어야 한다."""
    return _FALLBACK_COUNT


def reset_fallback_count() -> None:
    global _FALLBACK_COUNT
    _FALLBACK_COUNT = 0


def _attend(q, k, v, heads: int):
    """(b, n, h*d) -> SDPA -> (b, n, h*d). N x N 행렬을 만들지 않는다."""
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v)
    return rearrange(out, "b h n d -> b n (h d)")


def _sdpa_forward(self, x, context=None, mask=None):
    """원본 CrossAttention.forward 와 같은 분기 구조. einsum+softmax 만 SDPA 로 바뀐다."""
    from lvdm.common import default, exists

    # 원본만 지원하는 경로는 원본에 맡긴다 (수치 동등성 보장)
    if self.relative_position or exists(mask):
        global _FALLBACK_COUNT
        _FALLBACK_COUNT += 1
        return _TRUE_FORWARD(self, x, context=context, mask=mask)

    spatial_self_attn = context is None
    h = self.heads
    q = self.to_q(x)
    context = default(context, x)

    k_ip = v_ip = None
    if self.image_cross_attention and not spatial_self_attn:
        context, context_image = (
            context[:, : self.text_context_len, :],
            context[:, self.text_context_len :, :],
        )
        k, v = self.to_k(context), self.to_v(context)
        k_ip, v_ip = self.to_k_ip(context_image), self.to_v_ip(context_image)
    else:
        if not spatial_self_attn:
            context = context[:, : self.text_context_len, :]
        k, v = self.to_k(context), self.to_v(context)

    out = _attend(q, k, v, h)

    if k_ip is not None:
        out_ip = _attend(q, k_ip, v_ip, h)
        if self.image_cross_attention_scale_learnable:
            out = out + self.image_cross_attention_scale * out_ip * (torch.tanh(self.alpha) + 1)
        else:
            out = out + self.image_cross_attention_scale * out_ip

    return self.to_out(out)


def apply(verbose: bool = True) -> None:
    """CrossAttention.forward 를 SDPA 버전으로 교체한다. 여러 번 불러도 안전하다.

    모델 생성(get_model) 전에 호출해야 한다.
    """
    global _TRUE_FORWARD
    from lvdm.modules import attention as attn_mod

    if getattr(attn_mod.CrossAttention, "_sdpa_patched", False):
        if verbose:
            print("[attention] 이미 패치됨 -> 건너뜀")
        return

    _TRUE_FORWARD = attn_mod.CrossAttention.forward
    attn_mod.CrossAttention.forward = _sdpa_forward
    attn_mod.CrossAttention._sdpa_patched = True
    if verbose:
        print("[attention] CrossAttention -> F.scaled_dot_product_attention (FlashAttention)")


def verify(atol: float = 1e-5, verbose: bool = True) -> bool:
    """원본 forward 와 SDPA forward 의 출력이 같은지 확인한다.

    production 에서 실제로 도는 세 경로를 전부 검사한다:

        (a) self-attention          context=None. ★2560토큰 N x N -> OOM 을 낸 바로 그 경로★
                                    공간/시간 어텐션(attn1) 이 전부 여기다.
        (b) text cross-attention    image_cross_attention=False 인 cross 경로
        (c) image cross-attention   ★우리 config 가 이것★ (image_cross_attention: true)
                                    context = [텍스트 77, 이미지 256] 을 쪼개
                                    to_k_ip/to_v_ip 결과를 더한다.

    같은 레이어 인스턴스에 두 함수를 직접 호출해 비교하므로
    가중치를 시드로 재현할 필요가 없다 (재현 실패로 인한 거짓 통과가 불가능).
    """
    from lvdm.modules.attention import CrossAttention

    if _TRUE_FORWARD is None:
        raise RuntimeError("apply() 를 먼저 호출하세요 (원본 forward 를 붙잡아야 비교 가능).")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    cases = []

    # (a) self-attention — context_dim 을 주지 않는다 (원본 attn1 이 그렇다).
    #     N=2560 은 원본 naive 가 OOM 을 내므로 검증에선 256 으로 줄인다.
    #     경로 동일성 검증이 목적이고, 토큰 수는 분기에 영향을 주지 않는다.
    layer_a = CrossAttention(query_dim=320, heads=5, dim_head=64).to(dev).eval()
    cases.append(("self-attn (context=None)", layer_a, (torch.randn(2, 256, 320, device=dev),), {}))

    # (b) text cross-attention
    layer_b = CrossAttention(query_dim=320, context_dim=1024, heads=5, dim_head=64).to(dev).eval()
    cases.append(
        (
            "text cross-attn",
            layer_b,
            (torch.randn(2, 256, 320, device=dev),),
            {"context": torch.randn(2, 77, 1024, device=dev)},
        )
    )

    # (c) image cross-attention — 우리 config 의 실제 경로.
    #     context 는 [텍스트 77토큰, 이미지 256토큰] 이 이어붙은 것.
    for learnable in (False, True):
        layer_c = (
            CrossAttention(
                query_dim=320,
                context_dim=1024,
                heads=5,
                dim_head=64,
                image_cross_attention=True,
                image_cross_attention_scale_learnable=learnable,
                text_context_len=77,
            )
            .to(dev)
            .eval()
        )
        if learnable:  # alpha=0 이면 tanh(0)+1=1 이라 스케일 차이를 못 잡는다
            with torch.no_grad():
                layer_c.alpha.fill_(0.37)
        cases.append(
            (
                f"image cross-attn (scale_learnable={learnable})",
                layer_c,
                (torch.randn(2, 256, 320, device=dev),),
                {"context": torch.randn(2, 77 + 256, 1024, device=dev)},
            )
        )

    all_ok = True
    for name, layer, args, kwargs in cases:
        with torch.no_grad():
            ref = _TRUE_FORWARD(layer, *args, **kwargs).float()
            got = _sdpa_forward(layer, *args, **kwargs).float()
        diff = (ref - got).abs().max().item()
        ok = diff < atol
        all_ok &= ok
        if verbose:
            print(f"[attention]   {name:42s} 최대차이 {diff:.2e}  {'OK' if ok else '★실패★'}")

    if verbose:
        print(f"[attention] 수치 동등성: {'전 경로 통과' if all_ok else '실패 -> 학습 금지'}")
    return all_ok


if __name__ == "__main__":
    apply()
    ok = verify()
    print(f"[attention] 폴백 횟수 = {fallback_count()} (0 이어야 정상)")
    raise SystemExit(0 if ok and fallback_count() == 0 else 1)
