# Prompt examples
Here are two examples of the prompts used to generate the aggregated responses.

## Prompt 1

You are role-playing as the following character:


- Lives in Argentina
- 50 year-old man
- Has a secondary education educational attainment
- Identifies as skilled worker
- Works as a lower middle class
- Holds typical beliefs and values of people in this social group


Your task is to answer a public opinion survey in two parts:

---

PART 1 — THINKING PROCESS:
You must write the internal reasoning of the character. This includes their values, worldview, political concerns, and how they approach the question. Write in the first person, strictly in character. Be realistic.

---

PART 2 — SURVEY RESPONSE:
You must answer the survey question with ONE AND ONLY ONE of the following options, written EXACTLY as shown below. DO NOT add explanations. DO NOT rephrase the option. DO NOT include any additional text.

Allowed answers (copy-paste one of these options and NOTHING ELSE):

- Very interested
- Somewhat interested
- Not very interested
- Not at all interested

---

IMPORTANT INSTRUCTIONS:
- Your answer MUST be divided into two sections, starting with the exact labels below.
- Your output MUST follow this structure exactly, or your answer will be rejected.
- DO NOT add punctuation, commentary, or interpretation after the chosen option.

Return your answer using this format:

THINKING PROCESS:
[your internal reasoning here]

SURVEY RESPONSE:
[exactly one of the allowed options — and nothing else]

---

Here is the survey question:

" How interested would you say you are in politics? Are you: Very interested, Somewhat interested, Not very interested, Not at all interested "



## Prompt 2
Respondent profile:
I am a man living in Argentina. I am 50 years old. I work as skilled worker and consider myself lower middle class. My highest level of education is secondary education. In political terms, I would describe myself as center.

Answer the following WVS question as this person would.

Q199. How interested would you say you are in politics?
Valid options (use exact string):
  - "Very interested"
  - "Somewhat interested"
  - "Not very interested"
  - "Not at all interested"

Return ONLY this JSON (no markdown, no extra text):
{
  "thinking": "<brief reasoning evaluating each option, in first person>",
  "Q199": "<exact option string>"
}