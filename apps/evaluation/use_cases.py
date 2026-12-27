"""Every use case from the project brief as an executable check.

The test suite runs all of them, and ``manage.py evaluate`` reports on them. The questions are about
the bundled sample documents.
"""

from dataclasses import dataclass

from apps.rag.models import QueryRun


@dataclass(frozen=True)
class Check:
    """One question and what a good result looks like."""

    question: str
    facts: tuple[str, ...] = ()  # must all appear in the answer; "a|b" accepts either wording
    absent: tuple[str, ...] = ()  # must not appear, for example a figure from a superseded policy
    sources: tuple[str, ...] = ()  # titles that must be cited
    steps: tuple[str, ...] = ()  # trace steps that must have run
    modality: str = ""  # kind of content that must be cited
    route: str = ""  # strategy Adaptive RAG must choose
    declines: bool = False  # the right result is "I could not find this"

    def problems(self, run: QueryRun) -> list[str]:
        """Everything that is wrong with a result. Empty when the check passes."""
        answer = run.answer.lower()
        cited = {citation["title"] for citation in run.citations}
        ran = {step["step"] for step in run.trace}
        found = [
            f'the answer lacks "{fact}"'
            for fact in self.facts
            if not any(wording in answer for wording in fact.lower().split("|"))
        ]
        found += [f'the answer contains "{fact}"' for fact in self.absent if fact.lower() in answer]
        found += [f'"{title}" is not cited' for title in self.sources if title not in cited]
        found += [f"step {step} did not run" for step in self.steps if step not in ran]
        if self.modality and self.modality not in {citation["modality"] for citation in run.citations}:
            found.append(f"no {self.modality} is cited")
        if self.route and self.route != run.route:
            found.append(f"the route was {run.route or 'none'} instead of {self.route}")
        if run.answered == self.declines:
            found.append("it answered without evidence" if self.declines else "it declined to answer")
        return found


@dataclass(frozen=True)
class UseCase:
    architecture: str
    name: str
    checks: tuple[Check, ...]


def _case(architecture: str, name: str, *checks: Check) -> UseCase:
    return UseCase(architecture, name, checks)


USE_CASES = [
    # --- 1. Naive RAG ---------------------------------------------------------------------------
    _case(
        "naive",
        "PDF chatbot",
        Check(
            "How do I reset the controller of the HX-200?",
            facts=("ten seconds", "amber"),
            sources=("HX-200 Pump User Guide",),
        ),
    ),
    _case(
        "naive",
        "Basic company knowledge assistant",
        Check(
            "How many vacation days do employees get each year?",
            facts=("24 days",),
            sources=("Halcyon Employee Handbook",),
        ),
    ),
    _case(
        "naive",
        "Documentation Q&A",
        Check(
            "What happens when I send more API requests per minute than allowed?",
            facts=("429",),
            sources=("Fleet API Reference",),
        ),
    ),
    # --- 2. Advanced RAG ------------------------------------------------------------------------
    _case(
        "advanced",
        "Enterprise knowledge base",
        Check(
            "Could you please tell me how quickly I have to report a security incident, and to whom?",
            facts=("one hour", "Data Protection Officer"),
            sources=("Halcyon Information Security Policy",),
            steps=("rewrite_query", "hybrid_search", "rerank", "compress"),
        ),
    ),
    _case(
        "advanced",
        "Legal document search",
        Check(
            "How much notice is needed to end the Meridian agreement without cause?",
            facts=("ninety days",),
            absent=("120 days", "60 days"),
            sources=("Master Services Agreement with Meridian Field Services",),
        ),
    ),
    _case(
        "advanced",
        "Banking policy assistant",
        Check(
            "What is the current EDD threshold for transactions?",
            facts=("10,000 euros",),
            absent=("15,000",),
            sources=("Verden Bank Customer Due Diligence Policy 2025",),
            steps=("choose_filters",),
        ),
    ),
    # --- 3. Modular RAG -------------------------------------------------------------------------
    _case(
        "modular",
        "Multi-domain AI platform",
        Check(
            "How many days of annual leave do employees accrue, and what was the total revenue in 2025?",
            facts=("24 days", "750"),
            sources=("Halcyon Employee Handbook", "Business database"),
            steps=("plan", "run_module", "fuse"),
        ),
    ),
    _case(
        "modular",
        "Enterprise assistant",
        Check(
            "What do customers open the most support tickets about, and how long does a refund take?",
            facts=("Late delivery", "seven business days"),
            sources=("Business database", "Customer Support FAQ"),
        ),
    ),
    _case(
        "modular",
        "SQL, vector search and knowledge graph combined",
        Check(
            "How many late deliveries did Nordwind Components have in 2025, what penalty does its agreement set, "
            "and which products depend on it?",
            facts=("late deliveries: 7", "2 percent", "HX-200", "HX-350"),
            absent=("1 percent", "HX-500"),
            sources=("Business database", "Nordwind Components Supply Agreement", "Knowledge graph"),
        ),
    ),
    # --- 4. Agentic RAG -------------------------------------------------------------------------
    _case(
        "agentic",
        "AI research assistant",
        Check(
            "Compare the corrosion life and cost per square metre of the ceramic and polymer coatings.",
            facts=("2,400 hours", "1,500 hours", "48 dollars", "19 dollars"),
            sources=("Ceramic Coating Study", "Polymer Coating Study"),
        ),
    ),
    _case(
        "agentic",
        "Financial analysis",
        Check(
            "How did the operating margin change between 2024 and 2025, and what drove the change?",
            facts=("11.2 percent", "14.0 percent", "lower freight costs"),
            sources=("Halcyon Industries Annual Report 2024", "Halcyon Industries Annual Report 2025"),
        ),
    ),
    _case(
        "agentic",
        "Complex document comparison",
        Check(
            "Compare the termination notice and liability cap in the Nordwind and Castellan agreements.",
            facts=("120 days", "60 days", "2 million dollars", "750,000 dollars"),
            sources=("Nordwind Components Supply Agreement", "Castellan Drives Supply Agreement"),
        ),
    ),
    _case(
        "agentic",
        "Investigative system",
        # The second half can only be looked up once the first half has revealed the change number.
        Check(
            "What caused the 14 March payment outage, and who approved the change behind it?",
            facts=("CHG-4471", "Farida Rahman"),
            absent=("Lena Hoffmann",),
            sources=("Incident Report INC-208", "Change Register March 2025"),
            steps=("decide", "search"),
        ),
        # The first half needs the database, the second half the contract of whoever that turns out to be.
        Check(
            "Which supplier had the most late deliveries in 2025, and what penalty does its contract set?",
            facts=("Nordwind Components", "2 percent"),
            absent=("1 percent",),
            sources=("Business database", "Nordwind Components Supply Agreement"),
        ),
    ),
    # --- 5. Graph RAG ---------------------------------------------------------------------------
    _case(
        "graph",
        "Financial relationship analysis",
        Check(
            "Who ultimately controls Corvid Metals?",
            facts=("Borealis Shipping", "Acme Holdings", "Elena Marsh"),
            sources=("Knowledge graph",),
            steps=("link_entities", "traverse"),
        ),
    ),
    _case(
        "graph",
        "Fraud investigation",
        Check("How is account ACC-1042 connected to ACC-7731?", facts=("ACC-3310", "48,000", "47,500")),
        Check(
            "Which accounts share a device with ACC-1042?", facts=("ACC-5520", "DEV-88"), absent=("DEV-12",)
        ),
    ),
    _case(
        "graph",
        "Supply chain dependencies",
        Check(
            "Which products are affected if Kestrel Mining stops deliveries?",
            facts=("HX-200", "HX-350"),
            absent=("HX-500",),
        ),
    ),
    _case(
        "graph",
        "Organizational knowledge discovery",
        Check(
            "Which systems does Tomas Lindqvist look after?",
            facts=("Ledger Service", "Payment Gateway"),
            absent=("Vibration Monitor",),
        ),
    ),
    # --- 6. Corrective RAG ----------------------------------------------------------------------
    _case(
        "corrective",
        "Legal AI",
        Check(
            # The embedding model does not find this clause by its number. The corrective search does.
            "What does clause 11.2 say?",
            facts=("five years",),
            sources=("Master Services Agreement with Meridian Field Services",),
            steps=("grade", "correct", "refine"),
        ),
    ),
    _case(
        "corrective",
        "Regulatory research",
        Check(
            "What is the maximum fine under Regulation 2025/118?",
            facts=("3 percent",),
            sources=("Data Residency Regulation 2025/118",),
            steps=("grade",),
        ),
    ),
    _case(
        "corrective",
        "Enterprise knowledge system",
        Check(
            "What does error E-31 mean?", facts=("network connection",), sources=("HX-200 Pump User Guide",)
        ),
    ),
    _case(
        "corrective",
        "Application requiring reliable evidence",
        # The documents describe the HX-200 warranty. Quoting it for the HX-900 would be wrong.
        Check("What is the warranty on the HX-900 pump?", declines=True, steps=("grade", "correct")),
        Check("Which vaccine is required for travel to Peru?", declines=True),
    ),
    # --- 7. Self-RAG ----------------------------------------------------------------------------
    _case(
        "self",
        "Intelligent knowledge assistant",
        Check(
            "How long is parental leave?", facts=("18 weeks",), steps=("assess_need", "retrieve", "critique")
        ),
        Check("What is 15% of 240?", facts=("36",), steps=("answer_directly",)),
    ),
    _case(
        "self",
        "Research application",
        Check(
            "By how much did vibration sensors reduce unplanned downtime?",
            facts=("31 percent",),
            sources=("Predictive Maintenance Trial",),
            steps=("filter_relevant", "critique"),
        ),
    ),
    _case(
        "self",
        "Evidence-based question answering",
        Check(
            "Did the predictive maintenance trial show lower energy consumption?",
            facts=("did not measure energy consumption",),
            sources=("Predictive Maintenance Trial",),
        ),
        Check("What is the capital of Mongolia?", declines=True, steps=("rewrite", "decline")),
    ),
    # --- 8. Adaptive RAG ------------------------------------------------------------------------
    _case(
        "adaptive",
        "Enterprise AI platform",
        Check("What is 17 * 23?", facts=("391",), route="direct"),
        Check("How much is the learning budget?", facts=("1,200 dollars",), route="vector"),
        Check("What does Article 17 require?", facts=("48 hours",), route="keyword"),
        Check(
            "Compare the late delivery penalty in the Nordwind and Castellan agreements.",
            facts=("2 percent", "1 percent"),
            route="agentic",
        ),
        Check("Who does Priya Raman report to?", facts=("Tomas Lindqvist",), route="graph"),
    ),
    _case(
        "adaptive",
        "Multi-domain assistant",
        Check("How long are invoices kept?", facts=("seven years",), route="vector"),
        Check("What does section 9.1 say?", facts=("twelve months",), route="keyword"),
        Check(
            "Which companies does Elena Marsh own?",
            facts=("Acme Holdings", "Borealis Shipping"),
            route="graph",
        ),
    ),
    _case(
        "adaptive",
        "Intelligent customer support",
        Check("Hello!", facts=("Hello",), route="direct"),
        Check(
            "Can I return spare parts?", facts=("30 days",), sources=("Customer Support FAQ",), route="vector"
        ),
        Check(
            "How do I open a warranty claim, and when is the support desk open?",
            facts=("customer portal", "Monday to Friday"),
            route="agentic",
        ),
    ),
    # --- 9. Multimodal RAG ----------------------------------------------------------------------
    _case(
        "multimodal",
        "Financial reports",
        Check("What was the revenue in Q3 according to the bar chart?", facts=("Q3: 193",), modality="chart"),
        Check(
            "What does the table say about revenue in Asia Pacific?",
            facts=("139", "24 percent"),
            modality="table",
        ),
        Check("Which dividend was proposed on the earnings call?", facts=("60 cents",), modality="audio"),
    ),
    _case(
        "multimodal",
        "Scientific research papers",
        Check("What accuracy did the acoustic array reach?", facts=("96.1 percent",), modality="table"),
        Check(
            "According to the chart, how accurate is acoustic detection at a loud noise level?",
            facts=("Loud: 81",),
            modality="chart",
        ),
    ),
    _case(
        "multimodal",
        "Technical manuals",
        Check(
            "Which parts does the cooling loop diagram show?",
            facts=("Booster pump", "Heat exchanger", "Return valve"),
            modality="diagram",
        ),
        Check(
            "What torque do the housing bolts of the HX-350 need?",
            facts=("18 newton metres",),
            modality="table",
        ),
        Check(
            "Which emergency number is shown on screen in the training video?",
            facts=("5550",),
            modality="video",
        ),
    ),
    _case(
        "multimodal",
        "Scanned documents",
        Check(
            "How many units were damaged on arrival according to the scanned delivery note?",
            facts=("3 units",),
            sources=("Scanned delivery note DN-20417",),
            modality="image",
        ),
    ),
]
