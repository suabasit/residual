"""Shared constants."""
SEED = 946

CATEGORIES = [
    "Food & mess",
    "Eating out & delivery",
    "Chai & snacks",
    "Transport",
    "Mobile & internet",
    "Study",
    "Shopping",
    "Outings & fun",
    "Health",
    "Other",
]

METHODS = ["Cash", "Card", "JazzCash", "Easypaisa", "bKash", "Nagad", "Other"]

CURRENCIES = {"PKR (Rs)": "Rs", "BDT (৳)": "৳", "INR (₹)": "₹", "USD ($)": "$"}

DEFAULT_SETTINGS = {
    "currency": "Rs",
    "allowance": 35000.0,
    "buffer": 1000.0,
}

DEFAULT_FIXED_BILLS = [
    {"name": "Hostel mess bill", "amount": 9000.0, "day": 2, "category": "Food & mess"},
    {"name": "Mobile package", "amount": 1200.0, "day": 5, "category": "Mobile & internet"},
    {"name": "Laundry", "amount": 800.0, "day": 15, "category": "Other"},
]


def money(x: float, cur: str = "Rs") -> str:
    """Format an amount like ``Rs 12,345`` (negative as ``−Rs 1,200``)."""
    sign = "−" if x < 0 else ""
    return f"{sign}{cur} {abs(x):,.0f}"
