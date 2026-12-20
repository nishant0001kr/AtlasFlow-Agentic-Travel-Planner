"""Small offline city guide. Use the last named destination for simple routes."""
import re

GUIDES = {
    "lucknow": ("Explore Bara Imambara and Rumi Darwaza together. Leave time for a walk around Hazratganj.",
                "Try kebabs in Chowk or basket chaat in Hazratganj. Ask about vegetarian options.",
                "Compare shared rooms near Charbagh. Confirm the total for all guests and nights, including taxes."),
    "kyoto": ("Fushimi Inari and the lanes of Higashiyama", "Yudofu and matcha sweets", "Compare guesthouses near Kyoto Station."),
    "singapore": ("Marina Bay and Chinatown", "Kaya toast and laksa", "Compare hostels close to an MRT station."),
    "manali": ("Hadimba Temple and Old Manali", "Siddu and local thali", "Compare homestays within walking distance of town."),
}


def local_ideas(request, generated):
    cities = re.findall(r"\b(?:" + "|".join(GUIDES) + r")\b", request.lower())
    if cities:
        return dict(zip(("sights", "food", "lodging"), GUIDES[cities[-1]]))
    if not isinstance(generated, dict):
        return {}
    return {key: value for key, value in generated.items()
            if isinstance(value, str) and len(set(value.lower().split())) >= 2}
