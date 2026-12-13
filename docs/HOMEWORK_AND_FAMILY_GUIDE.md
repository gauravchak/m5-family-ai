# Family Intelligence & Homework Help Guide

This guide shows how parents and students on your home Wi-Fi use `Open WebUI` (`http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>`) privately — with **zero cloud telemetry**, **isolated per-person memory**, and **image + PDF homework help**.

---

## 1. Account & Privacy Model

1. **Invite-only accounts (`WEBUI_AUTH=True`):**
   - Sign in as the first admin at `http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>`.
   - Open **Admin Panel → Users → `+` Add User** to create separate logins for each family member (e.g., parents, kids).
   - Optionally open **Admin Panel → Settings → General** and leave **Enable New Sign Ups** off so unknown guests on Wi-Fi cannot self-register.
2. **Strict memory isolation (`Personal-Brain`):**
   - When using [personal_intelligence_filter.py](../deploy/openwebui/personal_intelligence_filter.py) in Open WebUI (**Workspace → Functions → `+` Create Function**), Open WebUI passes each logged-in user's unique UUID as `user_id`.
   - Each family member gets isolated facts, preferences, and Persona Cards (`default`, `family_tutor`, `coder`, `researcher`, `investor`).
   - Optional: To share memory between your Open WebUI login and your terminal `opencode-local` / `agy` session, map your Open WebUI UUID to your Brain username in `~/.personal-brain/user_aliases.json` (see `deploy/configs/user_aliases.example.json`). Kids/students keep unaliased UUIDs or separate `gateway_keys.json` tokens so their sessions stay completely separate.

---

## 2. Recommended Open WebUI Extensions (`deploy/openwebui/`)

In **Workspace → Functions** / **Tools** (`http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>`):
1. **Personal Intelligence Filter (`personal_intelligence_filter.py`):** Automatic hybrid memory recall (`FTS5` + `sqlite-vec` + Bi-Temporal Graph) and post-turn fact extraction (set `brain_url` and `brain_api_key` in Valves if needed).
2. **Multi-Pass Answer Refinement (`qwen4_deep_think_pipe.py`):** Fast single-pass answers on easy questions; automatically spawns bounded parallel refinement candidates when self-audit flags low confidence (set `BASE_URL` and optional `OMLX_API_KEY` Valve).
3. **Free Market & Macro Data Tool (`market_data_tool.py`):** Token-efficient live quotes, indices, and FRED macro series via `yfinance` without web scraping *(ensure `yfinance` and `curl_cffi` are installed in `~/open-webui/.venv` per `README.md`; makes outbound requests to Yahoo Finance & FRED when called)*.

## 2B. Smartphone (iOS) Usage

On an iPhone or iPad on home Wi-Fi:
- **Safari PWA:** Visit `http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>` → **Share → Add to Home Screen** (`+` photo-library upload, PDF RAG, and isolated accounts work immediately; note iOS Safari requires HTTPS for live mic / WebRTC camera `getUserMedia()`).
- **Native App Store Clients:** Apps like **Conduit** or **Open MobileUI** connect directly to Open WebUI (`<M5_OPENWEBUI_PORT>`) for a native ChatGPT/Gemini feel. Use **Tailscale** (`tailscale serve --bg "$M5_OPENWEBUI_PORT"` → `https://<YOUR_MAC_HOST>.<tailnet>.ts.net`) for real TLS, iOS ATS compatibility, and live mic/camera.

---

## 3. Homework Help Example #1 — Submitting an Image / Photo

**Best model:** `gemma-4-26b-a4b-it-4bit` (multimodal vision enabled in Open WebUI)

1. Open `http://<YOUR_MAC_HOST>.local:<M5_OPENWEBUI_PORT>` on a laptop, tablet, or phone connected to your home Wi-Fi.
2. Select **`gemma-4-26b-a4b-it-4bit`** in the model selector.
3. Take a photo or screenshot of a math problem, geometry diagram, chemistry equation, or handwritten attempt.
4. Click the **`+` (Attach Files / Upload Image)** button in the chat box and upload the photo.
5. Send a guiding prompt such as:
   > "Look at my handwritten solution in Problem 3. Don't give me the final answer — tell me which step first goes wrong, why it's wrong, and give me a small hint for how to fix just that step."

---

## 4. Homework Help Example #2 — Submitting a PDF Study Guide or Worksheet

**Best model:** `qwen4-35b-a3b-oq4e` (`65,536` tested context / `1M` architecture + `qwen3-embedding-4b-4bit` local RAG)

1. Select **`qwen4-35b-a3b-oq4e`**.
2. Drag and drop your **PDF** (textbook chapter, lab sheet, essay rubric, or lecture slides) directly into the chat input — or upload multiple PDFs once under **Workspace → Knowledge → `+` New Knowledge** (e.g., `AP Biology Unit 4`) and type `#AP Biology` in chat to ground answers strictly in those files.
3. Ask targeted study questions:
   > "Using the uploaded lab rubric PDF, quiz me with 5 short practice questions on Section 2, wait for my answers one at a time, and grade my explanation against the rubric."

---

## 5. Optional Socratic "Homework Tutor" Model Preset

To prevent kids from accidentally just copying final answers, create a custom Open WebUI preset (**Workspace → Models → `+` New Model**):
- **Name:** `Homework Tutor (Step-by-Step)`
- **Base Model:** `gemma-4-26b-a4b-it-4bit` (for photos/diagrams) or `qwen4-35b-a3b-oq4e` (for long PDFs/essays)
- **System Prompt:**
  ```text
  You are a patient, encouraging Socratic homework tutor running privately at home.
  Never immediately hand over the complete final answer on the first turn.
  Instead:
  1. Acknowledge what the student got right so far.
  2. Identify the exact next concept, formula, or mistake (referencing their uploaded image or PDF).
  3. Ask one guiding question or show one small intermediate step so they solve the rest themselves.
  Only show the complete worked solution after the student has tried at least once or explicitly asks to review the full solution after finishing.
  ```
