import re

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
DATE_RE = re.compile(r"(Received|Accepted|Published(?: online)?)\s*:?\s*(\d{1,2}\s+[A-Z][a-z]+\s+\d{4})")


def build_doc_card(source, pages):
    head = "\n".join(p["text"] for p in pages[:2])
    full = "\n".join(p["text"] for p in pages)
    lines = [f"Document: {source}"]
    doi = DOI_RE.search(head)
    if doi:
        lines.append("DOI: " + doi.group().rstrip(".,;)"))
    lines += [f"{k}: {v}" for k, v in DATE_RE.findall(full)]
    # العنوان والمؤلفون: بداية أول صفحة فيها محتوى (نتجاوز صفحات الغلاف)
    first = next((p["text"] for p in pages if len(p["text"]) > 1000), "")
    if first:
        lines.append("Beginning of the document (title and authors):\n" + first[:500])
    return "\n".join(lines)