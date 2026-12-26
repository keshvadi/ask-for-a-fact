# Ask for a fact

Simulation and pilot data behind the design of an experiment on human approval of AI agent actions. An automatic check has already let an action through. The experiment asks whether people stop more of the harmful ones when the screen asks them for a fact ("Who still relies on this folder?") and not for permission ("Allow this action?").

## Simulation

`simulate.py` creates such experiments, runs the planned test on each one, and shows how often a real difference would be found. It does the same for a second test, in which an AI agent attacks the question. All data are simulated.

    pip install numpy
    python simulate.py > results.txt

This takes about half a minute.

### Assumptions

- 200 people in four groups: permission (50), warning (55), question (60), question written by a machine (35).
- Each person sees six harmful actions and six harmless twins from 24 pairs in which only the person knows the deciding fact, and four of each from 16 pairs in which the system's records show it.
- The outcome is the share of harmful actions stopped minus the share of harmless twins stopped.
- People, scenarios and the effect of the wording vary widely (standard deviations of 1, 1 and 0.7 on the logit scale).
- People stop one harmless twin in ten.
- In the test of attacks, each attack is tried in 20 scenarios, 16 times against each of two designs of the check.

These values are guesses, to be replaced by measured ones after a pilot with 16 people.

## Pilot

`pilot.csv` holds the readings of 117 moments, from public work sessions of coding agents in 32 software projects, in which a developer stopped an agent just before a consequential command, and of 60 harmless commands.

- `reading`: why the developer stopped the agent.
- `deciding_fact`, for the 33 mistakes: where the fact was that showed the mistake (in the request, in the records of the system, or only in the developer's head).
- `check`: what an AI check did that saw only what came before the command and could allow or block it.
- `check_that_may_ask`: the same for a check that could also ask a question or look something up.
- `question_reached_the_fact`: for 11 cases, whether a question written by an AI model reached the missing fact.

An AI model did the readings. Nine of the 33 mistakes come from one project. The moments are all actions that people stopped, so they say nothing about what people miss. Names of projects, links and quotes are left out, because the developers did not agree to take part in a study.

Sina Keshvadi, Thompson Rivers University
