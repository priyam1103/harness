import json

ESCALATE_AT = 4  # the 4th identical call with the same result escalates instead of running


class LoopGuard:
    """Spots an agent calling the same tool with the same arguments and getting the same result.
    Tools always run (no caching); repeats get a note, and the 4th repeat escalates.
    A different result resets the count: that's progress (or polling), not a loop."""

    def __init__(self):
        self.seen = {}  # call key -> (last result text, how many times in a row it came back the same)

    @staticmethod
    def key(call) -> str:
        return f"{call['name']}|{json.dumps(call['args'], sort_keys=True, default=str)}"

    def should_escalate(self, call) -> bool:
        """Before running: would this be the 4th same-result repeat?"""
        _, count = self.seen.get(self.key(call), (None, 0))
        return count + 1 >= ESCALATE_AT

    def record(self, call, result: str) -> str | None:
        """After running: remember the result; return a note for the model if it's a repeat."""
        key = self.key(call)
        last, count = self.seen.get(key, (None, 0))
        count = count + 1 if result == last else 1
        self.seen[key] = (result, count)
        if count < 2:
            return None
        nth = {2: "2nd", 3: "3rd"}.get(count, f"{count}th")
        warning = " If you call it again with the same arguments, you will be stopped." if count + 1 >= ESCALATE_AT else ""
        return (
            f"\n\n[Note from Harness: this is the {nth} time you called {call['name']} with these exact "
            f"arguments and got the same result. Try something different or give your answer.{warning}]"
        )

    def reset(self, call) -> None:
        self.seen.pop(self.key(call), None)
