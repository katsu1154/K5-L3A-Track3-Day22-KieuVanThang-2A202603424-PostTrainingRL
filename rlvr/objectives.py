"""Scalar exercises for grouped policy objectives."""

import math


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _sample_std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if (not isinstance(rewards, list) or any(not _finite_number(value) for value in rewards) or
            isinstance(G, bool) or not isinstance(G, int) or G < 1 or
            len(rewards) % G != 0 or not _finite_number(eps) or eps < 0 or
            not isinstance(scale, str) or scale not in {"group", "batch", "none"}):
        raise ValueError("Tham số advantage ngoài miền hợp lệ.")
    if not rewards:
        return [], 0.0
    batch_std = _sample_std(rewards)
    advantages, zero_std = [], 0
    groups = [rewards[index:index + G] for index in range(0, len(rewards), G)]
    for group in groups:
        mean = sum(group) / len(group)
        group_std = _sample_std(group)
        scale_std = group_std if scale in {"group", "none"} else batch_std
        if scale_std <= 1e-8:
            zero_std += 1
        denominator = (group_std + eps if scale == "group" else
                       batch_std + eps if scale == "batch" else 1.0)
        if denominator == 0:
            advantages.extend([0.0] * len(group))
        else:
            advantages.extend((value - mean) / denominator for value in group)
    return advantages, zero_std / len(groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    if (not _finite_number(ratio) or ratio < 0 or not _finite_number(adv) or
            not _finite_number(eps_low) or eps_low < 0 or
            (eps_high is not None and
             (not _finite_number(eps_high) or eps_high < 0))):
        raise ValueError("Tham số clip ngoài miền hợp lệ.")
    high = eps_low if eps_high is None else eps_high
    clipped = min(max(ratio, 1 - eps_low), 1 + high)
    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if (not isinstance(per_token, list) or not isinstance(mask, list) or
            len(per_token) != len(mask) or not isinstance(loss_type, str) or
            loss_type not in {"grpo", "dapo"}):
        raise ValueError("Batch loss hoặc loss_type không hợp lệ.")
    selected_losses = []
    total, token_count = 0.0, 0
    for losses, row_mask in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(row_mask, list) or
                len(losses) != len(row_mask) or
                any(not _finite_number(loss) for loss in losses) or
                any(type(value) is not int or value not in (0, 1) for value in row_mask)):
            raise ValueError("Hàng loss hoặc mask không hợp lệ.")
        kept = [loss for loss, keep in zip(losses, row_mask) if keep]
        selected_losses.append(sum(kept) / len(kept) if kept else 0.0)
        total += sum(kept)
        token_count += len(kept)
    if loss_type == "grpo":
        return sum(selected_losses) / len(selected_losses) if selected_losses else 0.0
    return total / token_count if token_count else 0.0
