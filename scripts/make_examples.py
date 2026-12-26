"""Draw made-up invoices for the demo. Every name and number in them is invented."""

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

LINES = [
    ("Morning News", "09/07/26", "09/13/26", 4, 350),
    ("Noon Report", "09/07/26", "09/13/26", 3, 225),
    ("Evening News at 6p", "09/07/26", "09/13/26", 5, 900),
    ("Late News", "09/14/26", "09/20/26", 2, 640),
    ("Sunday Football", "09/20/26", "09/20/26", 1, 4200),
]

CONDITIONS = (
    "Notwithstanding to whom bills are rendered, advertiser, agency and service, jointly and severally, "
    "remain obligated to pay the amount of any bills",
    "until payment in full is received. Payment by advertiser to agency or to service shall not constitute "
    "payment to station. No conditions on contracts,",
    "insertion orders, copy instructions or correspondence count when they conflict with the above terms. "
    "Two week advance cancellation notice is required.",
    "The station does not discriminate in the sale of advertising time, and will accept no advertising "
    "placed with an intent to discriminate by race or ethnicity.",
)


def new_form(path):
    """A form that the reader has never seen."""
    page = Canvas(path, pagesize=letter)
    write = page.drawString
    page.setFont("Helvetica-Bold", 14)
    write(260, 750, "CONTRACT")
    page.setFont("Helvetica", 8)
    write(40, 730, "KXMP-TV")
    write(40, 718, "1200 Example Avenue")
    write(40, 706, "Springfield, OR 97477")
    write(300, 730, "Contract / Revision")
    write(420, 730, "Alt Order #")
    write(300, 718, "4471902 /")
    write(420, 718, "33120077")
    write(300, 700, "Advertiser")
    write(300, 688, "Citizens for Example Parks")
    write(300, 670, "Product")
    write(300, 658, "Ballot Measure 12")
    write(300, 640, "Contract Dates")
    write(420, 640, "Estimate #")
    write(300, 628, "09/07/26 - 09/20/26")
    write(420, 628, "118")
    write(40, 670, "And:")
    write(60, 658, "Sample Media Group")
    write(60, 646, "88 Placeholder Street")
    write(60, 634, "Portland, OR 97201")
    write(300, 610, "Property")
    write(420, 610, "Account Executive")
    write(300, 598, "KXMP")
    write(420, 598, "Pat Doe")
    y = 570
    for x, name in zip(
        (40, 70, 110, 165, 220, 380, 430, 500),
        ("Line", "Ch", "Start Date", "End Date", "Description", "Spots", "Rate", "Amount"),
        strict=True,
    ):
        write(x, y, name)
    for n, (name, first, last, spots, rate) in enumerate(LINES, 1):
        y -= 16
        row = (
            f"{n}",
            "KXMP",
            first,
            last,
            name,
            f"{spots}",
            f"${rate:,.2f}",
            f"${spots * rate:,.2f}",
        )
        for x, text in zip((40, 70, 110, 165, 220, 380, 430, 500), row, strict=True):
            write(x, y, text)
    total = sum(s * r for *_, s, r in LINES)
    write(380, y - 30, "Totals")
    write(430, y - 30, "Gross Amount")
    write(500, y - 30, f"${total:,.2f}")
    write(430, y - 44, "Net Amount")
    write(500, y - 44, f"${total * 0.85:,.2f}")
    write(40, 60, "This is a made-up document for a demo.")
    page.save()


def common_form(path, wrong_total=False):
    """The arrangement that many stations use, so the reader knows it. Places are shares of the page."""
    page = Canvas(path, pagesize=letter)
    width, height = letter

    def write(x, y, text, size=8, bold=False):
        page.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        page.drawString(x * width, height * (1 - y), text)

    def row(y, *cells, size=7.5):
        for x, text in cells:
            write(x, y, text, size)

    row(0.034, (0.03, "Contract Agreement Between:"), (0.70, "Print Date   08/31/26"))
    row(0.034, (0.87, "Page  1  of  1"))
    write(0.42, 0.052, "CONTRACT", 15, True)
    for y, text in (
        (0.081, "KXMP"),
        (0.097, "1200 Example Road"),
        (0.112, "Springfield, OR  97477"),
        (0.128, "(541) 555-0100"),
    ):
        write(0.20, y, text, 9, True)
    row(0.079, (0.66, "Contract / Revision"), (0.81, "Alt Order #"))
    row(0.094, (0.68, "4471902"), (0.75, "/"))
    row(0.111, (0.50, "Advertiser"), (0.79, "Original Date  / Revision"))
    write(0.50, 0.127, "Citizens for Example Parks", 8, True)
    row(0.127, (0.80, "08/27/26"), (0.87, "/"), (0.89, "08/31/26"))
    row(0.140, (0.50, "Contract Dates"), (0.66, "Estimate #"))
    write(0.50, 0.156, "09/07/26 - 09/20/26", 8, True)
    row(0.156, (0.66, "118"))
    row(0.173, (0.50, "Product"))
    write(0.50, 0.188, "Ballot Measure 12", 8, True)
    row(0.200, (0.03, "And:"))
    row(0.200, (0.66, "Billing Cycle"), (0.745, "Billing Calendar"), (0.88, "Cash/Trade"))
    row(0.217, (0.66, "EOM/EOC"), (0.745, "Calendar"), (0.88, "Cash"))
    write(0.15, 0.226, "Sample Media Group", 8.5, True)
    write(0.15, 0.240, "88 Placeholder Street", 8.5, True)
    write(0.15, 0.254, "Portland, OR  97201", 8.5, True)
    row(0.238, (0.66, "Property"), (0.745, "Account Executive"), (0.88, "Sales Office"))
    write(0.66, 0.253, "KXMP", 8, True)
    row(0.253, (0.75, "Pat Doe"), (0.88, "Local"))
    row(0.267, (0.66, "Special Handling"))
    row(0.298, (0.66, "Demographic"))
    row(0.312, (0.66, "Adults 35+"))
    row(0.329, (0.88, "Total Ratings"))
    row(0.344, (0.88, "210.00"))
    row(0.361, (0.66, "Agy Code"), (0.75, "Advertiser Code"), (0.87, "Product 1/2"))
    row(0.392, (0.66, "Agency Ref"), (0.81, "Advertiser Ref"))
    row(0.431, (0.43, "Start/End"), (0.65, "Spots/"))
    row(0.445, (0.03, "*Line"), (0.08, "Ch"), (0.11, "Start Date"), (0.18, "End Date"))
    row(0.445, (0.25, "Description"), (0.43, "Time"), (0.54, "Days"), (0.60, "Length"))
    row(0.445, (0.65, "Week"), (0.72, "Rate"), (0.76, "Rtn"), (0.80, "Type"), (0.84, "Spots"))
    row(0.445, (0.91, "Amount"))
    y = 0.462
    for n, (name, first, last, spots, rate) in enumerate(LINES, 1):
        page.line(0.03 * width, height * (1 - y + 0.011), 0.97 * width, height * (1 - y + 0.011))
        row(y, (0.03, "N"), (0.05, f"{n}"), (0.07, "KXMP"), (0.115, first), (0.18, last))
        row(y, (0.25, name), (0.43, "M-F 6a-7a"), (0.63, ":30"), (0.80, "NM"), (0.86, f"{spots}"))
        row(y, (0.91, f"${spots * rate:,.2f}"))
        y += 0.012
        row(y, (0.08, "Start Date"), (0.16, "End Date"), (0.23, "Weekdays"), (0.33, "Spots/Week"))
        row(y, (0.46, "Rate"), (0.51, "Rating"))
        y += 0.012
        row(y, (0.04, "Week:"), (0.08, first), (0.16, last), (0.23, "MTWTF--"), (0.37, f"{spots}"))
        row(y, (0.45, f"${rate:,.2f}"), (0.51, "14.00"))
        y += 0.020
    total = sum(s * r for *_, s, r in LINES) + (1000 if wrong_total else 0)
    spots = f"{sum(s for *_, s, _ in LINES)}"
    net, share = f"${total * 0.85:,.2f}", f"(${total * 0.15:,.2f})"
    write(0.55, y + 0.006, "Totals", 9)
    row(y + 0.006, (0.85, spots), (0.91, f"${total:,.2f}"))
    y += 0.045
    row(y, (0.03, "Time Period"), (0.19, "# of Spots"), (0.28, "Gross Amount"))
    row(y, (0.40, "Agency Comm."), (0.54, "Net Amount"))
    for name in ("08/31/26 -09/27/26", "Totals"):
        y += 0.018
        row(y, (0.03, name), (0.24, spots), (0.31, f"${total:,.2f}"), (0.44, share), (0.56, net))
    write(0.03, 0.86, "Signature:", 9, True)
    write(0.50, 0.86, "Date:", 9, True)
    row(0.914, (0.33, "(* Line Transactions: N = New, E = Edited, D = Deleted)"))
    for n, text in enumerate(CONDITIONS):
        write(0.03, 0.926 + n * 0.0095, text, 7.5)
    row(0.98, (0.03, "This is a made-up document for a demo."), (0.70, "Not a real contract"))
    page.save()


common_form("examples/known-form.pdf")
common_form("examples/known-form-wrong-total.pdf", wrong_total=True)
new_form("examples/new-form.pdf")
