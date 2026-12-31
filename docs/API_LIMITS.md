# Free LLM API limits (checked from live docs; re-check before the final evaluation)

Limits change often. Numbers below are as the docs showed them, with what could NOT be verified.

## Groq (console.groq.com/docs/rate-limits)
- Table (probably the free plan; the page's own plan labelling was ambiguous, so this is an inference):
  openai/gpt-oss-120b and openai/gpt-oss-20b: 10 RPM, 100 RPD, 8K TPM, 200K TPD.
- Binding limit: **100 requests/day** (one 100-question run uses the whole day) and 8K tokens/min.
- Card for the free tier: not stated. Data: no retention of inference inputs by default; training use not stated.

## OpenRouter (':free' models; openrouter.ai/docs/api-reference/limits + faq)
- 20 RPM. **50 requests/day** with fewer than 10 credits purchased; 1000/day after buying 10 credits (not allowed: zero budget).
- Too small for 100 questions per day. Rejected.

## Google Gemini API (aistudio.google.com/docs/rate-limits, /pricing)
- Free tier exists, no billing required. Many Flash-Lite / Flash preview models are listed as free.
- **Free-tier RPM/TPM/RPD for text models were NOT stated on the fetched pages.** Read them from your own AI Studio dashboard.
- Free-tier content is "used to improve our products". So never send private or sensitive text on the free tier. PubMedQA is public, so it is fine.
- Limits are per project, not per key. Daily quota resets at midnight Pacific time.
- Part of the pricing page was read via a model summary, not verbatim.

## Consequence for the design
- Every LLM call goes through ONE client with an on-disk response cache (re-running costs nothing) and a rate limiter.
- "LLM calls per query" is logged separately from cache hits, so the metric stays honest.

## Verified by the student from the AI Studio dashboard
gemini-3.5-flash-lite free tier, text-out: 15 RPM, 250K TPM, 500 RPD.
(Smoke test: 1 real call 1.76 s; repeat served from cache.) Groq gpt-oss-20b smoke test also OK (0.51 s).
Budget: 100 questions = 100 requests (~7 min at 4.1 s spacing). Three 100-question methods fit in one day (300 < 500).
Flat-scan (one call per stored summary) will NOT fit; run it on a small subset or report its call count analytically.
