---
name: meeting-notes
description: Turn rough meeting notes or a transcript into a clean meeting-notes file with decisions and action items.
---

# Meeting notes

1. Read the template at `template.md` in this skill's folder with read_file, and follow it exactly.
2. Fill in date, attendees and topic from the input. Write "Unknown" if missing; don't invent.
3. Decisions: only things that were actually agreed.
4. Action items: one per line as `- [ ] <owner>: <task> (due <date or "no date">)`.
5. Save with create_file as `meeting-notes-<YYYY-MM-DD>.md`.
