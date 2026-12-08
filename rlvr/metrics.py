"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _valid_name(value):
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if (any(isinstance(value, bool) or not isinstance(value, int)
            for value in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("n, c hoặc k ngoài miền hợp lệ.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not isinstance(a, dict) or not isinstance(b, dict) or
            not isinstance(families, dict) or not a or set(a) != set(b) or
            set(a) != set(families) or
            any(not _valid_name(identifier) for identifier in a) or
            any(not _finite_number(value) for value in a.values()) or
            any(not _finite_number(value) for value in b.values()) or
            any(not _valid_name(family) for family in families.values()) or
            isinstance(iters, bool) or not isinstance(iters, int) or iters < 1 or
            isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("Đầu vào paired bootstrap không hợp lệ.")
    ordered_families = {}
    deltas = {identifier: a[identifier] - b[identifier] for identifier in sorted(a)}
    for identifier in sorted(a):
        ordered_families.setdefault(families[identifier], []).append(identifier)
    ordered = [(family, ordered_families[family])
               for family in sorted(ordered_families)]
    rng = random.Random(seed)
    bootstrapped = []
    for _ in range(iters):
        sampled = []
        for _, identifiers in ordered:
            size = len(identifiers)
            sampled.extend(deltas[identifiers[rng.randrange(size)]]
                           for _ in range(size))
        bootstrapped.append(sum(sampled) / len(sampled))
    bootstrapped.sort()
    low_index = math.ceil(0.025 * iters) - 1
    high_index = math.ceil(0.975 * iters) - 1
    mean_delta = sum(deltas[identifier] for identifier in sorted(deltas)) / len(deltas)
    return mean_delta, bootstrapped[low_index], bootstrapped[high_index]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if (not isinstance(k_list, (list, tuple)) or
            any(isinstance(k, bool) or not isinstance(k, int) or k < 1
                for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải chứa các số nguyên dương duy nhất.")
    if not rows:
        return {}

    required = {"checkpoint", "family", "id", "sample_idx", "greedy",
                "formatted", "truncated", "correct", "length"}
    grouped = {}
    seen_samples = set()
    families_by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError("Row thiếu trường bắt buộc.")
        if any(not _valid_name(row[key]) for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family và id phải là chuỗi không rỗng.")
        if (isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int) or
                row["sample_idx"] < 0 or
                any(type(row[key]) is not bool for key in ("greedy", "formatted", "truncated")) or
                type(row["correct"]) is not int or row["correct"] not in (0, 1) or
                isinstance(row["length"], bool) or not isinstance(row["length"], int) or
                row["length"] < 0):
            raise ValueError("Giá trị row ngoài miền hợp lệ.")
        pair = (row["checkpoint"], row["id"])
        if pair in families_by_id and families_by_id[pair] != row["family"]:
            raise ValueError("Một ID không thể thuộc nhiều family trong checkpoint.")
        families_by_id[pair] = row["family"]
        sample_key = (*pair, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError("sample_idx bị trùng trong checkpoint và ID.")
        seen_samples.add(sample_key)
        grouped.setdefault(row["checkpoint"], {}).setdefault(row["id"], []).append(row)

    def summarize_group(group_rows):
        by_id = {}
        for row in group_rows:
            by_id.setdefault(row["id"], []).append(row)
        ordinary_counts = []
        for identifier, item_rows in by_id.items():
            greedy_rows = [row for row in item_rows if row["greedy"]]
            ordinary = [row for row in item_rows if not row["greedy"]]
            if len(greedy_rows) != 1 or not ordinary:
                raise ValueError("Mỗi checkpoint/id cần một greedy và ít nhất một sample.")
            if k_list and max(k_list) > len(ordinary):
                raise ValueError("k vượt quá số sample thường.")
            ordinary_counts.append((identifier, ordinary))
        result = {}
        for k in k_list:
            result[f"pass_at_{k}"] = sum(
                pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
                for _, samples in ordinary_counts
            ) / len(ordinary_counts)
        greedy_rows = [row for row in group_rows if row["greedy"]]
        result.update({
            "greedy_accuracy": sum(row["correct"] for row in greedy_rows) / len(greedy_rows),
            "format_rate": sum(row["formatted"] for row in group_rows) / len(group_rows),
            "truncation_rate": sum(row["truncated"] for row in group_rows) / len(group_rows),
            "mean_length": sum(row["length"] for row in group_rows) / len(group_rows),
        })
        return result

    summaries = {}
    for checkpoint in sorted(grouped):
        checkpoint_rows = [row for item_rows in grouped[checkpoint].values()
                           for row in item_rows]
        summary = summarize_group(checkpoint_rows)
        by_family = {}
        for family in sorted({row["family"] for row in checkpoint_rows}):
            family_rows = [row for row in checkpoint_rows if row["family"] == family]
            by_family[family] = summarize_group(family_rows)
        summary["by_family"] = by_family
        summaries[checkpoint] = summary
    return summaries
