---
name: trip-planning
description: Plan a trip itinerary. Use when the user wants help planning travel, a holiday or a weekend away.
---

# Trip planning

1. Before planning, use ask_user to learn what's missing (ask one thing at a time, with options):
   - destination (if not given)
   - number of days
   - budget: Budget / Mid-range / Luxury
   - interests: Food / Nature / History / Nightlife
2. Use web_search at most twice for current things to do at the destination.
3. Write a day-by-day plan: Morning / Afternoon / Evening for each day, one line each.
4. Add a "Rough cost" line per day that fits the budget.
5. Save with create_file as `trip-<destination>.md` and reply with a 2-line summary.
