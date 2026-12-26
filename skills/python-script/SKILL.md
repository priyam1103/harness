---
name: python-script
description: Write a standalone Python script file following house conventions (type hints, main guard, argparse).
---

# Python script conventions

1. Start with a module docstring: one line saying what the script does.
2. Standard library only, unless the user names a package.
3. Type hints on every function.
4. Put the logic in functions; parse arguments with argparse in `main()`.
5. End with:
   ```python
   if __name__ == "__main__":
       main()
   ```
6. Keep it under 60 lines. No comments that restate the code.
7. Save with create_file as `<snake_case_name>.py`, then tell the user how to run it.
