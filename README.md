# Resume Ranker

[Open Resume Ranker](https://resume-ranker-1106691942.snigdhobanerjee2001.workers.dev/)

Try the sample workspace without signing in. Compare ranked candidates, ask “Who used Docker and AWS?” or run an ATS test.

## 1. Sign up or log in

1. Select **Sign up / Log in → Create account**. Choose a username and a password of 15–128 characters.
2. Select **Set up authenticator**. Scan the QR code with an authenticator app or enter the setup key manually.
3. Save all eight single-use recovery codes separately from your password. Enter the six-digit authenticator code and select **Finish sign-up**.

Sign in with your username, password and authenticator code. Lost your phone? Select **Use recovery code**. There is no email or SMS reset.

## 2. Rank résumés

1. Select **New review**. Paste up to 6,000 characters into **Job requirements** or select **Load job description** to import a PDF or TXT file.
2. Upload via **Choose resumes** or select **Saved resumes**. You can combine both.
3. Leave **Enable MiniLM** on for semantic matching. Select **Save and rank** for new uploads or **Rank resumes** for saved files.

| Upload limit | Maximum |
|---|---|
| Per review | 40 résumés, 40 MB total |
| Per résumé | 8 MB, 25 pages, 100,000 characters |
| Saved per account | 100 résumés, 64 MB total |

Use TXT or PDF files with selectable text. Run optical character recognition (OCR) on scans first.

In **Candidates**, search by name and open a row to inspect matched terms, missing terms and source passages. The default match score combines term coverage (55%), semantic similarity (30%) and evidence in professional sections (15%). Use **Edit review** to change the requirements or candidate set.

## 3. Ask résumés

In **Ask resumes**, choose **All candidates** or select one person for follow-ups. Type a question and select **Ask**.

- “What is this candidate’s current designation?”
- “How much work experience do they have?”
- “Which projects demonstrate Python skills?”
- “What measurable results did they achieve?”

Check the quoted passages, section names and page numbers below each answer. Experience estimates count overlapping months once and treat ongoing roles as continuing through the current month. Year-only dates produce approximate totals.

## 4. Run an ATS test

Open **ATS test** and choose a résumé. The applicant tracking system (ATS) estimate scores job terms, semantic fit, applied evidence and document structure.

- **Job alignment** shows the points earned and missing requirements.
- **Parsing checks** flag unclear headings, missing employment dates and unreadable text.
- **Parsed sections** let you inspect titles, roles, projects, skills, achievements, education, certifications and other extracted content.

Recheck your revised résumé against the same job description. Commercial ATS scores may differ.

## 5. Manage reviews and settings

| Control | What you can do |
|---|---|
| **Performance** | Compare median and 95th-percentile ranking and Q&A times, passage counts and new embeddings. |
| **Settings → Analysis engine** | Choose MiniLM or keyword matching. Import weights, restore defaults or export training features. MiniLM downloads on first use and runs on WebGPU or CPU. |
| **Saved resumes** | Reuse, download or delete encrypted files. Check each file’s expiry date. |
| **Settings → Account protection** | Replace your authenticator or add a passkey. Once enabled, the passkey is also required at sign-in, including when using a recovery code. |
| **Settings → Clear review** | Remove the local review while keeping saved files. **Delete profile** removes the account, saved résumés and sessions. |

If a usage-limit banner appears, follow its guidance and check the reset time when shown.
