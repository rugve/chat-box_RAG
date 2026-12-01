"""

All the facts are made up on purpose. That way, if the chatbot gets one right, you know it
came from the PDF and not from the AI's general knowledge. evaluate.py asks 50 questions
about these files.
"""

from pathlib import Path

import pymupdf

HANDBOOK = [
    "Acme Corp Employee Handbook - Vacation Policy. Every full-time employee receives 25 days "
    "of paid vacation per year. Unused vacation days can be carried over to the next year, up to a "
    "maximum of 5 days. Vacation requests should be submitted at least two weeks in advance "
    "through the HR portal and are approved by the direct manager. Sick leave is separate and "
    "does not count against vacation days.",

    "Acme Corp Employee Handbook - Remote Work. Employees may work remotely up to 3 days per "
    "week. The mandatory in-office days are Tuesday and Thursday. Remote workers receive a "
    "one-time home office allowance of 400 euros for a desk and chair. Working remotely from "
    "another country is limited to 20 days per year and needs written approval from HR.",

    "Acme Corp Employee Handbook - Expenses. Expense reports must be submitted within 30 days "
    "of the purchase. Meals during business travel are reimbursed up to 45 euros per day. "
    "Flights must be booked in economy class unless the trip is longer than 8 hours. Receipts "
    "are required for any single expense above 25 euros.",

    "Acme Corp Employee Handbook - Health and Benefits. Acme Corp pays 90 percent of the premium "
    "for private health insurance for employees and 50 percent for their spouses. The company "
    "also pays 300 euros per year toward a gym membership. Dental care is covered up to 500 "
    "euros per year.",

    "Acme Corp Employee Handbook - Working Hours. Standard working hours are 9:00 to 17:30 with "
    "a 45-minute lunch break. Core hours, when everyone must be reachable, are 10:00 to 15:00. "
    "Overtime must be approved in advance and is compensated with time off at a rate of 1.5 "
    "hours for every hour worked.",

    "Acme Corp Employee Handbook - IT Security. Passwords must be at least 14 characters long "
    "and changed every 90 days. Employees must use two-factor authentication on all company "
    "accounts. Lost laptops or phones must be reported to the IT helpdesk within 2 hours. "
    "Personal USB sticks are not allowed on company computers.",
]

MANUAL = [
    "Aurora Kettle Manual - Specifications. The Aurora kettle holds 1.7 liters of water and has "
    "a power rating of 2200 watts. It switches off automatically when the water boils. The "
    "stainless steel body is dishwasher safe only for the lid. The power cord is 0.75 meters "
    "long and the kettle weighs 1.2 kilograms.",

    "Aurora Kettle Manual - Cleaning. To remove limescale, mix equal parts white vinegar and "
    "water, fill the kettle to the maximum line, boil it, and let it stand for 15 minutes. Then "
    "rinse it three times with clean water. Descale the kettle once a month in hard-water areas.",

    "Aurora Kettle Manual - Safety. Never fill the kettle above the MAX line or below the MIN "
    "line, which marks 0.5 liters. Do not put the base in water. The outer body stays cool to "
    "the touch, but the lid and the steam vent get hot while the water boils. Keep the kettle "
    "out of reach of children.",

    "Aurora Kettle Manual - Troubleshooting. If the kettle does not heat, check that it sits "
    "firmly on its base and that the base is plugged in. A blinking blue light means the kettle "
    "has boiled dry and the safety cutoff has switched it off. Let it cool for 10 minutes before "
    "using it again. A steady red light means the descaling reminder is active.",
]

GUIDE = [
    "Harbor City Visitor Guide - Getting Around. A single tram ticket costs 2.40 euros and is "
    "valid for 90 minutes. The 3-day Harbor Pass costs 35 euros and includes unlimited trams and "
    "ferries. Trams run from 5:30 in the morning until midnight. The airport is connected by "
    "the Line 9 train, which takes 25 minutes.",

    "Harbor City Visitor Guide - Museums. The Maritime Museum is open Tuesday to Sunday from "
    "10:00 to 18:00 and is closed on Mondays. Entry costs 12 euros for adults, and children "
    "under 6 enter free. The Clock Tower offers guided tours at 11:00 and 15:00 and costs 8 "
    "euros. The Old Fort is free to visit on the first Sunday of every month.",

    "Harbor City Visitor Guide - Seasons and Food. The best time to visit is between May and "
    "September, when the average temperature is 24 degrees Celsius. The city is famous for its "
    "smoked fish soup, which is served in most harbor restaurants. The annual Lantern Festival "
    "takes place in the second week of October. Most restaurants close between 15:00 and 18:00.",
]

DOCS = {
    "company_handbook.pdf": HANDBOOK,
    "aurora_kettle_manual.pdf": MANUAL,
    "harbor_city_guide.pdf": GUIDE,
}


def make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontsize=12)
    doc.save(path)
    doc.close()


if __name__ == "__main__":
    out = Path(__file__).parent / "sample_pdfs"
    out.mkdir(exist_ok=True)
    for filename, pages in DOCS.items():
        make_pdf(out / filename, pages)
    print("Created:", *DOCS, sep="\n  ")
