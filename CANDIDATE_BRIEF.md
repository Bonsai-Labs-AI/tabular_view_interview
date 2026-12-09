# Before your interview

You're getting this repository a few days before your interview so that we can spend the 90 minutes on the system itself: no setup, no warm-up exercise. Plan on two to three hours with it. There is nothing to hand in.

## What the product does

Lawyers choosing an arbitrator want to compare candidates side by side. This app builds that comparison as a table: each row is an arbitrator, each column is a question ("How often has she awarded compound interest?"), and each cell is filled by an agent that searches that arbitrator's documents — awards, procedural orders, hearing transcripts, articles, news — and answers with citations to the passages it relied on.

The documents are in `data/documents/`, one folder per arbitrator. They are synthetic but written to look like the real thing, including their length.

## Before the interview

1. **Run it.** Follow the Quickstart in [README.md](README.md). Create a table, start it, watch the cells fill, and open a few citations against the source documents.
2. **Read the code end to end.** Follow one cell from the HTTP request to the queue, the worker, the agent, the database, the event stream and back to the UI.
3. **Go deeper on the side that matches your role:**
   - **AI Engineer:** read some documents for one arbitrator yourself. Run the evaluation described in the README's *Evaluation* section: stage 1 first, then the agent stage on a few questions. Form a view on where the pipeline loses information, and why.
   - **Fullstack:** run a table with many columns, then run the chaos harness described in the README's *Chaos harness* section and read its scenarios and invariants. Work out how claims, leases, the reaper, the LLM gateway and the event stream behave when a worker dies, a client disconnects, a message goes missing or a call is repeated. Expect to extend the system in the room: we'll give you a new requirement and a scenario that checks it; you'll implement it and make it pass. Have the harness working on your machine before the interview.
4. **Bring:**
   - A walkthrough you lead, about 10 minutes: how the system works, and the three changes you would make before real customers use it, ranked, with your reasoning. Notes are fine; no slides.
   - One thing you're not sure about, which we'll dig into together.

## Ground rules

- Use whatever tools you normally use, AI assistants included. In the interview we'll ask you to explain your reasoning in your own words, including where your tools were wrong.
- You're welcome to change code while exploring. If you do, bring the diff and we'll discuss it. You don't need to fix anything in advance.
- **Costs.** The app and the eval call the OpenAI API. Stage 1 of the eval only embeds the queries and costs a fraction of a cent. The agent stage costs roughly $0.10–0.15 per question, so a 6-question run (the default) is under a dollar. Please don't run all 104 questions. Each table cell is a similar agent run. The chaos harness runs against a fake LLM and needs no API key, so the Fullstack prep beyond running the app costs nothing. If you need an API key, ask us and we'll send one with a spending cap.

## The interview

Your walkthrough, then a deep dive into one part of the system (possibly a production scenario to work through), then a design discussion about where the system goes next, then your questions for us. We'll interrupt and sometimes disagree with you on purpose. If you still think you're right, say so and tell us why.
