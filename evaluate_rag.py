"""Offline document ranking regression set, independent of model credentials."""
from atlasflow.rag import get_retriever

CASES = {
    "travel_documents.md": [
        "Do I need a transit visa?", "passport validity for international travel",
        "entry requirements at the border", "documents for immigration",
        "passport expiry date", "check visa eligibility",
    ],
    "booking_safety.md": [
        "refund policy for hotel bookings", "verify a flight fare before payment",
        "avoid booking scams", "check cancellation terms", "baggage fees",
        "safe payment for reservations",
    ],
    "budget_framework.md": [
        "daily food spending", "emergency cash buffer", "allocate my trip budget",
        "cost breakdown and contingency", "estimate expenses for activities",
        "how much for accommodation and transport",
    ],
    "responsible_itinerary.md": [
        "avoid overpacking a day with sightseeing", "rest after arrival",
        "rainy day alternatives", "group nearby attractions",
        "schedule time between stops", "accessible activities for older travelers",
    ],
}


def evaluate():
    retriever = get_retriever()
    ranks = []
    for expected, queries in CASES.items():
        for query in queries:
            sources = list(dict.fromkeys(hit.source for hit in retriever.search(query, limit=len(retriever.chunks))))
            rank = sources.index(expected) + 1 if expected in sources else 0
            ranks.append(rank)
            if rank != 1:
                print(f"Miss: {query} | expected {expected} | rank {rank or 'absent'}")
    n = len(ranks)
    print(f"Top 1: {ranks.count(1)}/{n} | Top 2: {sum(r in (1, 2) for r in ranks)}/{n} | MRR: {sum(1/r for r in ranks if r)/n:.3f}")


if __name__ == "__main__":
    evaluate()
