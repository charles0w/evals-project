# I built an eval harness for my trading bot. It told me not to trade.

*Draft, written by an AI assistant from the project's data. The numbers are checked. The first-person voice is a stand-in, so edit it into your own before publishing.*

My paper-trading bot has a simple idea. When a big company reports surprisingly good earnings, its stock is supposed to keep drifting up for a while. A small statistical model and an LLM analyst both look at each report, and if they agree, the bot buys an option.

After six months it had 190 graded predictions and a 44.7% hit rate. I wanted to know what was wrong with it. Here is what I found.

## The bot had been dead for 105 days

The weekly report kept arriving, and it kept saying 190 predictions, 44.7%. In mid-September the LLM's API key had run out of credit. The code called the LLM before it logged anything, so when the LLM failed, the healthy half of the bot stopped logging too. It slept through an entire earnings season.

There was an alarm for this. It was a line in the weekly summary, and the weekly summary was written by the same LLM.

There was a second alarm: the daily job was failing, in red. It had been failing in red since August, over an unrelated login. A light that is always red tells you nothing.

**Lesson: compute your alarms, and never leave one ringing.**

## The model was right 53% of the time. So was "always up".

A 53% hit rate sounds like a small edge. Then I scored the laziest strategy I could think of on the same stocks and days: always say "up". It got 53.2%. So did my model, to the decimal, because 93% of its calls were "up".

**Lesson: a hit rate without a baseline is decoration.**

## The backtest looked great, on the years it had studied

On 2023 to 2026 the model's favorite stocks beat its least favorite by 0.78% over five days. That is a strong result (t = 3.9). Those are also, roughly, the years it was trained on.

On 2008 to 2022, which it had never seen, the same model lost 0.30%.

**Lesson: ask which years the model has already seen.**

## The LLM never got a number wrong, and it still didn't help

The obvious suspect was hallucination. I checked all 212 numbers in its write-ups. None contradicted the source data, though 41 of them could not be checked.

Its calls were right 32% of the time. When I read all forty, I saw why that number was misleading too. In 36 of them the analyst was politely saying "don't trade this", and my code logged a prediction anyway. In 28 the earnings report was already more than five days old, outside the window the strategy is built for.

**Lesson: read the outputs. Accurate is not the same as useful, and your metric may be grading your plumbing.**

## Then I tested 27 better ideas, and none passed

AI agents collected ideas from papers, open code and forums. Before running anything I wrote down the rules: which years count, which direction each idea should go, and how strong a result had to be. With 27 ideas, pure luck would usually hand me at least one "winner", so the bar had to be high.

None cleared it. The most useful table was this one, comparing stocks with the best and worst earnings surprises from 2008 to 2022:

| When | Best minus worst |
|---|---|
| the 20 days before the report | +1.0% |
| the report itself | +2.3% |
| the 20 days after, when my bot trades | +0.3% |
| random days, same stocks | +0.4% |

The money is made before and during the report. My bot shows up afterwards.

Briefly, there was a promising one. An average of ten signals cleared the lower of my two bars. A second AI agent, rebuilding my test without seeing my code, could not reproduce it. It had found a sign error in mine.

**Lesson: write the rules first, and have someone rebuild the good news.**

## What I am doing now

I am not funding the bot. That is the result, and I learned it on paper instead of with real money.

The bot goes back to collecting data, graded against the market instead of against zero. The LLM is getting a different job: answering specific yes-or-no questions about each report, instead of predicting prices. I do not know whether that will work. This time I will know how to tell.

---

*Everything here can be checked: [protocols and results](../research/), [the harness](../harness/), [the outage fix](https://github.com/charles0w/ai-trading-bot/pull/1). Two caveats. The price data leaves out delisted companies. And the judge I use to grade write-ups has not been checked against human labels yet, so I have not leaned on it here. None of this is investment advice.*
