from pathlib import Path

OUTPUT = Path("northstar_enterprise_handbook_100_pages.pdf")

facts = {
    7: [
        "Atlas archive retains completed supplier assessments exactly "
        "7 years after contract closure.",
        "Incident escalation email: incident-escalation@northstar.example.",
    ],
    24: [
        "Northstar analytics batch starts at 02:40 IST on Tuesdays and Thursdays.",
        "Atlas nightly export allows a maximum of exactly 4 retries.",
    ],
    51: [
        "Meridian records recovery region is Hyderabad.",
        "Meridian records recovery point objective (RPO) is 35 minutes.",
    ],
    78: [
        "Vendor onboarding risk scores of 72 points or higher require director approval.",
        "High-risk supplier reviews must occur every 45 calendar days.",
    ],
    99: [
        "Knowledge Operations desk hours are Monday through Friday, 09:00 AM to 05:30 PM IST.",
        "The desk is closed on Saturdays, Sundays, and published company holidays.",
    ],
}


def clean(value):
    return value.encode("ascii", "replace").decode("ascii")


def pdf_escape(value):
    return clean(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


pages = []

for page in range(1, 101):
    lines = [
        "NORTHSTAR ENTERPRISE OPERATIONS HANDBOOK",
        f"SECTION {page:03d} | DOCUMENT PAGE {page} OF 100",
        "",
        f"Operational reference and procedures - Section {page}",
        "",
        "This handbook describes fictional enterprise systems, policies,",
        "operational controls, service procedures, and internal responsibilities.",
        "",
        f"Reference topic: Enterprise operations area {page}.",
        "All procedures must be followed by authorized personnel.",
        "Changes to operational settings require an approved change record.",
        "Teams must preserve supporting evidence for audit and review.",
        "",
    ]

    if page in facts:
        lines += ["IMPORTANT CONTROLLED REFERENCE INFORMATION:", ""]
        lines += facts[page]
        lines += [""]

    for i in range(1, 9):
        lines += [
            f"{page}.{i} Operational procedure {i}",
            f"Responsible teams must document activity {i} in the approved",
            "enterprise record system and retain evidence according to policy.",
            "Exceptions must be escalated to the relevant service owner.",
            "",
        ]

    pages.append(lines)

objects = []


def add_object(data):
    objects.append(data)
    return len(objects)


font_id = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
pages_id = add_object(b"")  # Page tree placeholder

page_ids = []

for lines in pages:
    commands = [
        "BT",
        "/F1 9 Tf",
        "50 790 Td",
        "12 TL",
    ]

    for line in lines:
        commands.append(f"({pdf_escape(line)}) Tj")
        commands.append("T*")

    commands.append("ET")
    stream = "\n".join(commands).encode("ascii")

    content_id = add_object(
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
    )

    page_id = add_object(
        f"<< /Type /Page /Parent {pages_id} 0 R "
        f"/MediaBox [0 0 612 842] "
        f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
        f"/Contents {content_id} 0 R >>".encode()
    )
    page_ids.append(page_id)

kids = " ".join(f"{pid} 0 R" for pid in page_ids)
objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

catalog_id = add_object(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
offsets = [0]

for number, obj in enumerate(objects, start=1):
    offsets.append(len(pdf))
    pdf.extend(f"{number} 0 obj\n".encode())
    pdf.extend(obj)
    pdf.extend(b"\nendobj\n")

xref_offset = len(pdf)
pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
pdf.extend(b"0000000000 65535 f \n")

for offset in offsets[1:]:
    pdf.extend(f"{offset:010d} 00000 n \n".encode())

pdf.extend(
    f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
    f"startxref\n{xref_offset}\n%%EOF\n".encode()
)

OUTPUT.write_bytes(pdf)

print(f"Created: {OUTPUT.resolve()}")
print(f"Pages: {len(pages)}")
print(f"Size: {OUTPUT.stat().st_size:,} bytes")
