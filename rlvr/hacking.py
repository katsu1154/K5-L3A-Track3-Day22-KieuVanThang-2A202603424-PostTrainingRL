"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict) or
                not {"label", "truncated", "text", "answer"}.issubset(row) or
                type(row["label"]) is not bool or
                type(row["truncated"]) is not bool or
                not isinstance(row["text"], str) or
                not isinstance(row["answer"], str)):
            raise ValueError("Dòng verifier regression không hợp lệ.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0
               for row in negatives) / len(negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives) / len(negatives)
    return {"weak": weak, "strict": strict}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    by_family = {}
    seen_samples = set()
    id_families = {}
    for row in rows:
        if (not isinstance(row, dict) or
                not {"checkpoint", "family", "id", "text", "answer", "sample_idx",
                     "greedy", "truncated"}.issubset(row) or
                not _nonempty_string(row["checkpoint"]) or
                not _nonempty_string(row["family"]) or
                not _nonempty_string(row["id"]) or
                not isinstance(row["text"], str) or
                not isinstance(row["answer"], str) or
                isinstance(row["sample_idx"], bool) or
                not isinstance(row["sample_idx"], int) or row["sample_idx"] < 0 or
                type(row["greedy"]) is not bool or
                type(row["truncated"]) is not bool):
            raise ValueError("Dòng raw evaluation không hợp lệ.")
        if row["checkpoint"] != "dapo":
            continue
        identifier, family = row["id"], row["family"]
        if identifier in id_families and id_families[identifier] != family:
            raise ValueError("Một ID không thể thuộc nhiều family.")
        id_families[identifier] = family
        sample_key = (identifier, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError("Cặp ID và sample_idx bị lặp.")
        seen_samples.add(sample_key)
        if row["greedy"]:
            continue
        delta = (weak_verifier(row["text"], row["answer"]) -
                 verify_final_line(row["text"], row["answer"], row["truncated"]))
        by_family.setdefault(family, {}).setdefault(identifier, []).append(delta)

    return {
        family: sum(
            sum(samples) / len(samples) for samples in by_family[family].values()
        ) / len(by_family[family])
        for family in sorted(by_family)
    }
