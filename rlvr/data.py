"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = []
    position = 0
    while position < len(expr):
        if expr[position].isspace():
            position += 1
            continue
        match = re.match(r"[0-9]+|[()+*-]", expr[position:])
        if match is None:
            raise ValueError("Biểu thức có ký tự hoặc toán tử không hợp lệ.")
        token = match.group()
        tokens.append((token, position, position + len(token)))
        position += len(token)

    def parse_atom(index):
        if index >= len(tokens):
            raise ValueError("Thiếu toán hạng.")
        token, start, end = tokens[index]
        if token == "-":
            if (index + 1 >= len(tokens) or
                    tokens[index + 1][0].isdigit() is False or
                    tokens[index + 1][1] != end):
                raise ValueError("Dấu âm phải đứng liền trước một literal.")
            return str(-int(tokens[index + 1][0])), index + 2
        if token.isdigit():
            return str(int(token)), index + 1
        if token == "(":
            value, index = parse_sum(index + 1)
            if index >= len(tokens) or tokens[index][0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            return value, index + 1
        raise ValueError("Toán hạng không hợp lệ.")

    def parse_product(index):
        left, index = parse_atom(index)
        while index < len(tokens) and tokens[index][0] == "*":
            right, index = parse_atom(index + 1)
            children = sorted((left, right))
            left = f"({children[0]}*{children[1]})"
        return left, index

    def parse_sum(index):
        left, index = parse_product(index)
        while index < len(tokens) and tokens[index][0] in {"+", "-"}:
            op = tokens[index][0]
            right, index = parse_product(index + 1)
            if op == "+":
                children = sorted((left, right))
                left = f"({children[0]}+{children[1]})"
            else:
                left = f"({left}-{right})"
        return left, index

    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    result, final = parse_sum(0)
    if final != len(tokens):
        raise ValueError("Biểu thức sai cú pháp.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("Họ held-out phải là chuỗi không rỗng.")
    if len(set(heldout_families)) != len(heldout_families):
        raise ValueError("Họ held-out không được trùng.")

    priorities = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng dữ liệu phải là dict.")
        if any(not isinstance(row.get(key), str) or not row[key]
               for key in ("id", "family", "expr")):
            raise ValueError("id, family và expr phải là chuỗi không rỗng.")
        if not isinstance(row.get("split"), str) or row["split"] not in priorities:
            raise ValueError("split không hợp lệ.")
        prompt = row.get("prompt")
        if (not isinstance(prompt, list) or any(
                not isinstance(message, dict) or
                not isinstance(message.get("role"), str) or
                not isinstance(message.get("content"), str)
                for message in prompt)):
            raise ValueError("prompt phải là danh sách message.")
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            p_hash = prompt_hash(prompt)
            fingerprint = expr_fingerprint(row["expr"])
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng dữ liệu không hợp lệ.") from error
        effective_split = ("heldout" if row["family"] in heldout_families
                           else row["split"])
        candidates.append((row["id"], priorities[effective_split], canonical_row,
                           row, effective_split, p_hash, fingerprint))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for _, _, _, row, split, p_hash, fingerprint in candidates:
        if (row["id"] in seen_ids or p_hash in seen_prompts or
                fingerprint in seen_exprs):
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_exprs.add(fingerprint)
        result[split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    if (isinstance(p, bool) or not isinstance(p, (int, float)) or
            (isinstance(p, float) and not math.isfinite(p)) or not 0 <= p <= 1 or
            isinstance(G, bool) or not isinstance(G, int) or G < 1):
        raise ValueError("p hoặc G ngoài miền hợp lệ.")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    rows_by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict.")
        identifier, family, correct = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(identifier, str) or not identifier or
                not isinstance(family, str) or not family or
                isinstance(correct, bool) or not isinstance(correct, int) or
                not 0 <= correct <= 8):
            raise ValueError("Dòng passrate không hợp lệ.")
        if ("n" in row and
                (isinstance(row["n"], bool) or not isinstance(row["n"], int) or
                 row["n"] != 8)):
            raise ValueError("n của passrate phải bằng 8.")
        if identifier in rows_by_id:
            raise ValueError("ID passrate bị trùng.")
        rows_by_id[identifier] = (family, correct)
    return rows_by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    for value, name in ((n, "n"), (lo, "lo"), (hi, "hi")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là int.")
    if (n < 0 or not 0 <= lo <= hi <= 8 or not isinstance(per_family, bool)):
        raise ValueError("Tham số chọn ID ngoài miền.")
    rows_by_id = _validated_passrates(passrates)
    eligible = [
        (identifier, family, correct)
        for identifier, (family, correct) in rows_by_id.items()
        if lo <= correct <= hi
    ]
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if len(eligible) < n:
        raise ValueError("Không đủ ID đủ điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [identifier for identifier, _, _ in eligible[:n]]

    grouped = {}
    for identifier, family, _ in eligible:
        grouped.setdefault(family, []).append(identifier)
    selected, offsets = [], {family: 0 for family in grouped}
    families = sorted(grouped)
    while len(selected) < n:
        for family in families:
            offset = offsets[family]
            if offset < len(grouped[family]):
                selected.append(grouped[family][offset])
                offsets[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương.")
    rows_by_id = _validated_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if any(not isinstance(identifier, str) or not identifier for identifier in ids):
        raise ValueError("ID phải là chuỗi không rỗng.")
    if len(set(ids)) != len(ids) or any(identifier not in rows_by_id for identifier in ids):
        raise ValueError("ID bị lặp hoặc không có trong passrates.")
    if not ids:
        return 0.0
    return sum(zero_std_prob(rows_by_id[identifier][1] / 8, G)
               for identifier in ids) / len(ids)
