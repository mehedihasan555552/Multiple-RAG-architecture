"""Benchmark questions, six of each kind, in two sets.

DEVELOPMENT was used to find and fix weaknesses, so results on it are flattering. TEST was written
after that work was finished and before it was run for the first time. Nothing was changed in response
to its results, so report those. None of the questions appears among the use cases.
"""

from .use_cases import Check

Questions = dict[str, list[Check]]

DEVELOPMENT: Questions = {
    "Plain fact": [
        Check("How many characters must a password have?", facts=("14 characters",)),
        Check("How long are access tokens of the Fleet API valid?", facts=("60 minutes",)),
        Check(
            "How often does the shaft seal of the HX-200 have to be replaced?",
            facts=("4,000 operating hours",),
        ),
        Check("How much can I spend on meals when travelling?", facts=("60 dollars",)),
        Check("When does the Rotterdam plant open?", facts=("May 2026",)),
        Check("How many people did Halcyon Industries employ at the end of 2025?", facts=("2,480",)),
    ],
    "Different wording": [
        Check("Can I work from abroad for a month?", facts=("20 days",)),
        Check("What do I do if someone steals my laptop?", facts=("service desk",)),
        Check("When will I get my money back for a returned part?", facts=("seven business days",)),
        Check("Are there fees if I send something back that I already opened?", facts=("10 percent",)),
        Check("How do you stop a supplier login from staying active forever?", facts=("90 days",)),
        Check("How much holiday can I take into next year?", facts=("5 unused days",)),
    ],
    "Exact reference": [
        Check("What does clause 4.3 say?", facts=("four hours",)),
        Check("What does Article 31 say?", facts=("1 July 2026",)),
        Check("What does section 14.3 say?", facts=("thirty days",)),
        Check("What does error E-22 mean?", facts=("too hot",)),
        Check("What was changed in CHG-4468?", facts=("certificates",)),
        Check("What does Article 9 require?", facts=("register of its processing activities",)),
    ],
    "Several parts": [
        Check(
            "Compare the payment terms and warranty in the Nordwind and Castellan agreements.",
            facts=("45 days", "30 days", "36 months", "24 months"),
        ),
        Check("How did revenue change between 2024 and 2025?", facts=("640 million", "750 million")),
        Check(
            "Which change caused the payment outage, and when was it approved?",
            facts=("CHG-4471", "12 March"),
        ),
        Check(
            "How many vacation days do I get, and how much is the learning budget?",
            facts=("24 days", "1,200 dollars"),
        ),
        Check(
            "Compare the limitations of the ceramic and polymer coatings.",
            facts=("300 degrees", "140 degrees"),
        ),
        Check(
            "How did the review cycle for high-risk customers change from 2022 to 2025?",
            facts=("24 months", "12 months"),
        ),
    ],
    "Relationships": [
        Check("Which components depend on Kestrel Mining?", facts=("MC-7", "TS-4")),
        Check("Who is the ultimate owner of Borealis Shipping?", facts=("Elena Marsh",)),
        Check("How are ACC-5520 and ACC-1042 connected?", facts=("DEV-88",)),
        Check(
            "Which systems are affected if the Ledger Service fails?",
            facts=("Payment Gateway", "Customer Portal"),
        ),
        Check(
            "Which products are affected if Castellan Drives stops deliveries?",
            facts=("HX-350",),
            absent=("HX-200",),
        ),
        Check("Who is the manager of Priya Raman's manager?", facts=("Ingrid Solheim",)),
    ],
    "Counts and totals": [
        Check(
            "Which supplier delivered late most often in 2024?",
            facts=("supplier: Castellan Drives, late deliveries: 5; supplier: Nordwind",),
        ),
        Check("How much did we spend with Orlo Seals in 2025?", facts=("54750|54,750",)),
        Check("What was the total revenue in Q2 2025?", facts=("183",)),
        Check("How many support tickets were about leaking seals?", facts=("support tickets: 9|9 ",)),
        Check("How much revenue did the services segment make in 2025?", facts=("188",)),
        Check(
            "How many late deliveries did Brightwater Castings have in 2025?",
            facts=("Brightwater Castings, late deliveries: 2|2 late|two late",),
        ),
    ],
    "Charts, scans, recordings": [
        Check("How much power does the HX-350 draw according to the chart?", facts=("6.8",)),
        Check(
            "What is the lead time for the D-90 motor in the price list?",
            facts=("Lead time in days: 35|35 days",),
        ),
        Check(
            "Which service comes right before the settlement queue in the platform diagram?",
            facts=("Ledger Service",),
        ),
        Check("When were the goods on the scanned delivery note received?", facts=("18 June 2025",)),
        Check("How much capital spending was announced on the earnings call?", facts=("45 million",)),
        Check("What is step 1 in the lockout training video?", facts=("main switch",)),
    ],
    "Not in the documents": [
        Check("What is the population of Norway?", declines=True),
        Check("What is the warranty on the HX-750 pump?", declines=True),
        Check("Who is the chief executive of Halcyon Industries?", declines=True),
        Check("How many parking spaces does the Rotterdam plant have?", declines=True),
        Check("What does clause 22.4 say?", declines=True),
        Check("What is the refund policy of Tarn Steelworks?", declines=True),
    ],
}

TEST: Questions = {
    "Plain fact": [
        Check("How many days per week can staff work from home?", facts=("three days per week",)),
        Check("How long are security logs kept?", facts=("400 days",)),
        Check("How many items does a list endpoint return per page?", facts=("50 items",)),
        Check("How much did free cash flow reach in the investor report?", facts=("83 million",)),
        Check("How many pumps took part in the predictive maintenance trial?", facts=("64 pumps",)),
        Check("What bolt torque does the HX-200 need during installation?", facts=("12 newton metres",)),
    ],
    "Different wording": [
        Check("Is there money for taking a training course?", facts=("1,200 dollars",)),
        Check("Where does the firm settle legal fights with Meridian?", facts=("arbitration in London",)),
        Check("Does the polymer layer survive hot water?", facts=("not suitable for hot water pumps",)),
        Check(
            "What should I send along when something breaks under guarantee?",
            facts=("photo of the serial number",),
        ),
        Check(
            "How big can a bank transfer be today before extra checks kick in at Verden?",
            facts=("10,000 euros",),
        ),
        Check("What caused the false warnings during the sensor study?", facts=("loose mounting brackets",)),
    ],
    "Exact reference": [
        Check("What does section 14.1 say?", facts=("three years",)),
        Check("What does Article 6 require?", facts=("inside the Union",)),
        Check("What does Article 23 say?", facts=("3 percent",)),
        Check("What does error E-17 mean?", facts=("running dry",)),
        Check("What was changed in CHG-4475?", facts=("restored the previous connection limit",)),
        Check("What does clause 14.2 say?", facts=("ninety days",)),
    ],
    "Several parts": [
        Check(
            "Compare the late delivery penalty and the scope of the Nordwind and Castellan agreements.",
            facts=("2 percent", "1 percent", "controllers and sensors", "electric motors"),
        ),
        Check("How did the number of employees change between 2024 and 2025?", facts=("2,310", "2,480")),
        Check(
            "How fast must a security incident be reported, and what does error E-31 mean?",
            facts=("one hour", "network connection"),
        ),
        Check(
            "Which account received money from ACC-1042, and who holds it?", facts=("ACC-3310", "Omar Haddad")
        ),
        Check(
            "Compare the layer thickness of the ceramic and polymer coatings.",
            facts=("80 micrometres", "120 micrometres"),
        ),
        Check(
            "What is the restocking fee, and how long does a pump take to ship?",
            facts=("10 percent", "four to six weeks"),
        ),
    ],
    "Relationships": [
        Check(
            "Which products contain parts made by Brightwater Castings?",
            facts=("HX-200",),
            absent=("HX-500",),
        ),
        Check("Who does Daniel Osei report to?", facts=("Ingrid Solheim",)),
        Check("Which companies does Acme Holdings control?", facts=("Borealis Shipping", "Corvid Metals")),
        Check(
            "How are Larkfield Trading and Pinecrest Consulting connected?",
            facts=("14 Quay Street|Viktor Dahl",),
        ),
        Check("Which systems does Daniel Osei look after?", facts=("Vibration Monitor",)),
        Check("Which systems depend on the Payment Gateway?", facts=("Customer Portal",)),
    ],
    "Counts and totals": [
        Check(
            "How many late deliveries did Castellan Drives have in 2024?",
            facts=("Castellan Drives, late deliveries: 5|5 late|five late",),
        ),
        Check("What was the total revenue in Q1 2024?", facts=("149",)),
        Check("How much did we spend with Castellan Drives in 2025?", facts=("902000|902,000",)),
        Check(
            "How many support tickets were about controller faults?",
            facts=("Controller fault, support tickets: 6|6 |six",),
        ),
        Check("How much revenue did the pumps segment make in 2024?", facts=("504",)),
        Check(
            "Which supplier do we spend the most with?", facts=("supplier: Castellan Drives, total spend",)
        ),
    ],
    "Charts, scans, recordings": [
        Check("How high was revenue in Q4 according to the bar chart?", facts=("201",)),
        Check("How accurate was the pressure sensor in the results table?", facts=("88.4 percent",)),
        Check("Which tool does the torque table list for the sensor mount?", facts=("Hex key 4",)),
        Check("Where are the goods from the scanned delivery note stored?", facts=("Warehouse 4",)),
        Check("What did revenue rise to according to the earnings call?", facts=("193 million",)),
        Check("Which component comes first in the cooling loop diagram?", facts=("Intake filter",)),
    ],
    "Not in the documents": [
        Check("What is the boiling point of copper?", declines=True),
        Check("How many employees does Verden Bank have?", declines=True),
        Check("What is the email address of Priya Raman?", declines=True),
        Check("What does error E-99 mean?", declines=True),
        Check("How much does the HX-200 weigh?", declines=True),
        Check("When was Nordwind Components founded?", declines=True),
    ],
}

SPLITS = {"test": TEST, "development": DEVELOPMENT}
KINDS = list(TEST)
