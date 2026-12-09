# Before your interview

You're getting this repository a few days before your interview so that we can spend the 90 minutes on the system itself: no setup, no warm-up exercise. Plan on two to three hours with it. There is nothing to hand in.

Do the steps for **everyone**, then the section for **your role**: [AI Engineer](#ai-engineer) or [Fullstack / Backend](#fullstack--backend).

## What the product does

Lawyers choosing an arbitrator want to compare candidates side by side. This app builds that comparison as a table: each row is an arbitrator, each column is a question ("How often has she awarded compound interest?"), and each cell is filled by an agent that searches that arbitrator's documents — awards, procedural orders, hearing transcripts, articles, news — and answers with citations to the passages it relied on.

The documents are in `data/documents/`, one folder per arbitrator. They are synthetic but written to look like the real thing, including their length.

## Everyone

1. **Run it.** Follow the Quickstart in [README.md](README.md). Create a table, start it, watch the cells fill, and open a few citations against the source documents. You don't need an API key for this: the Quickstart's demo mode runs the app on a fake LLM.
2. **Read the code end to end.** Follow one cell from the HTTP request to the queue, the worker, the agent, the database, the event stream and back to the UI.
3. **Prepare what to bring:**
   - A walkthrough you lead, about 10 minutes: how the system works, and the three changes you would make before real customers use it, ranked, with your reasoning. Notes are fine; no slides.
   - One thing you're not sure about, which we'll dig into together.

## AI Engineer

Your focus is retrieval and the agent: how well the system finds and uses what's in the documents.

- Read some documents for one arbitrator yourself.
- Run the evaluation described in the README's *Evaluation* section: stage 1 first, then the agent stage on a few questions.
- Form a view on where the pipeline loses information, and why.

**You'll need an OpenAI API key** for the evaluation and for real (non-demo) tables. Ask us and we'll send one with a spending cap. Stage 1 of the eval only embeds the queries and costs a fraction of a cent. The agent stage costs roughly $0.10–0.15 per question, so a 6-question run (the default) is under a dollar. Please don't run all 104 questions. Each table cell is a similar agent run.

## Fullstack / Backend

Your focus is the execution layer: how cells get scheduled, run, recovered and streamed to the UI.

- Run a table with many columns.
- Run the chaos harness described in the README's *Chaos harness* section, and read its scenarios and invariants.
- Work out how claims, leases, the reaper, the LLM gateway and the event stream behave when a worker dies, a client disconnects, a message goes missing or a call is repeated.

**In the interview you'll extend the system.** We'll give you a new requirement and a scenario that checks it, and you'll implement it and make it pass, on your own machine with your own tools. **Have the chaos harness working before the interview.** If `docker compose run --rm chaos --scenario baseline` doesn't pass for you, tell us beforehand.

You don't need an API key: the chaos harness and demo mode both run on a fake LLM, so your prep costs nothing.

## Ground rules

- Use whatever tools you normally use, AI assistants included. In the interview we'll ask you to explain your reasoning in your own words, including where your tools were wrong.
- You're welcome to change code while exploring. If you do, bring the diff and we'll discuss it. You don't need to fix anything in advance.
- Pull the latest version of the repository on the day of the interview.

## The interview

Your walkthrough, then a deep dive into one part of the system (possibly a production scenario to work through), then a design discussion about where the system goes next, then your questions for us.
