# I built an eval harness for my trading bot. It told me not to trade.

*Draft, written by an AI assistant from the project's data. The numbers are checked. The first-person voice is a stand-in, so edit it into your own before publishing.*

My paper-trading bot has a simple idea. When a big company reports surprisingly good earnings, its stock is supposed to keep drifting up for a while. A small statistical model and an LLM analyst both look at each report, and if they agree, the bot buys an option.

Its weekly report said 190 graded predictions and a 44.7% hit rate. I wanted to know what was wrong with it. Here is what I found.

## The bot had been dead for 105 days

The weekly report kept arriving, and it kept saying 190 predictions, 44.7%. (Even that was muddled: 38 of the 190 came from an older method. The earnings bot had made 152 calls in seven weeks and got 48% right.) In mid-September the LLM's API key had run out of credit. The code called the LLM before it logged anything, so when the LLM failed, the healthy half of the bot stopped logging too. It slept through an entire earnings season.

The report did print "days since newest entry", and it climbed to 105. It was one row in a table, with nothing watching it. The only thing meant to turn it into a warning was a summary written by the same LLM that had died.

There was a second alarm: the daily job was failing, in red. It had been failing in red since August, over an unrelated login. A light that is always red tells you nothing.

**Lesson: compute your alarms, and never leave one ringing.**

## The model was right 53% of the time. So was "always up".

A 53% hit rate sounds like a small edge. Then I scored the laziest strategy I could think of on the same stocks and days: always say "up". It got 53.2%. So did my model, to the decimal. It had said "up" 103 times out of 111, and its 8 "down" calls went 4 for 8.

**Lesson: a hit rate without a baseline is decoration.**

## The backtest looked great, in the years it was built in

From 2023 to 2026 the model's favorite stocks beat its least favorite by 0.78% over five days. That is a strong result (t = 3.9). Those are also the years it was trained on.

From 2008 to 2022, which it had never seen, the same model lost 0.30%.

The easy explanation is that it memorized its homework. That is not quite right: it did well on hundreds of companies it was probably never trained on. It learned a pattern that paid in those years and had not paid before. Whether that was luck or a real change, I cannot tell. Neither is a reason to bet on it.

**Lesson: test on years the model has never seen.**

## I could not catch the LLM in a wrong number, and it still didn't help

The obvious suspect was hallucination. I checked the 212 numbers in its write-ups. 171 matched the source data, none contradicted it, and 41 could not be checked because the bot had not saved them.

Its calls were right 13 times out of 40. Reading all forty showed how little that number meant. In 36 of them the analyst was politely saying "don't trade this", and the code logged a prediction anyway. In 28 the earnings report was already more than five days old, outside the window the strategy is built for. Only one call out of forty was a proper test of the strategy.

**Lesson: read the outputs. Accurate is not the same as useful, and your metric may be grading your plumbing.**

## Then I tested 27 better ideas, and none passed

AI agents collected ideas from papers, open code and forums. Before each batch of tests the rules were written down: which years count, which direction each idea should go, and how strong a result had to be. (The last three ideas combined earlier ones, so those rules were written after the first 24 had failed.) With 27 ideas, pure luck would usually hand me at least one "winner", so the bar had to be high.

None cleared it. (One scraped past a lower bar, and fell back under it on a stricter test.) The most useful table was this one, comparing stocks with the best and worst earnings surprises from 2008 to 2022:

| When | Best minus worst |
|---|---|
| the 20 trading days before the report | +1.4% |
| the report itself | +2.3% |
| the 5 days after, when my bot trades | +0.1% |
| the 20 days after | +0.3% |

The money is made before and during the report. My bot shows up afterwards. (Some studies do find a drift over two or three months. I found a hint of one since 2023, too weak to count.)

Briefly, there was a promising one. An average of ten signals cleared the lower of my two bars. A second AI agent, rebuilding my test without seeing my code, could not reproduce it. It had found a sign error in mine.

**Lesson: write the rules first, and have someone rebuild the good news.**

## What I am doing now

I am not funding the bot. That is the result, and I learned it on paper instead of with real money.

The bot goes back to collecting data, graded against the market instead of against zero. The LLM is getting a different job: answering specific yes-or-no questions about each report, instead of predicting prices. I do not know whether that will work. This time I will know how to tell.

---

*Everything here can be checked: [protocols and results](../research/), [the harness](../harness/), [the outage fix](https://github.com/charles0w/ai-trading-bot/pull/1). Two caveats. The price data leaves out delisted companies, which could be hiding some of the effect I failed to find. And the judge I use to grade write-ups has not been checked against human labels yet, so I have not leaned on it here. None of this is investment advice.*
