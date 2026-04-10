# Identity - Community CRM & Pod Network

A professional networking platform that bridges Discord with a structured database and automated referral engine.

## Core Engines

### 1. Weekly Pod Network (Mini-BNI Evolution)
- **Automatic Shuffling**: Every Sunday at Midnight IST, the bot groups members into pods of 5.
- **Diversity Logic**: The algorithm ensures no role overlap and prioritizes distinct industries.
- **Engagement**: Use `/intro` to pitch, `/vouch` to pass leads, and `/trust` to build reputation.

### 2. Gated Pitching Lobby
- **Vetting**: Founders use `/pitch` to post to the lobby.
- **Investor Access**: Investors react with 👍. If threshold met, the founder is invited to a VIP lounge.

### 3. Identity Database
- **Onboarding**: A multi-step form built with Next.js 14.
- **Search**: Use `/find` to discover professionals by industry or role across the server.

---

## Commands

| Command | Usage |
| :--- | :--- |
| `/setup-server` | Admin only. Initializes categories and roles. |
| `/intro` | Post a 300-char pitch in your active pod. |
| `/vouch` | Refer a lead to a pod member (requires their DM confirmation). |
| `/trust` | Grant a trust point to a peer. |
| `/pod pause` | Skip the next weekly shuffle. |
| `/find` | Search the member database. |
| `/pitch` | Submit a startup pitch to the lobby. |

---

## Setup Instructions

### 1. Supabase
- Run `schema.sql` in your SQL Editor.
- Note your Project URL and Anon Key.

### 2. Discord
- Enable `Message Content` and `Guild Members` intents.
- Redirect URI for OAuth2: `[YOUR_URL]/api/auth/callback/discord`.

### 3. Deployment
- **Web**: Deploy `/web` to Vercel. Set `NEXT_PUBLIC_` variables.
- **Bot**: Deploy `/bot` to Render. Set `DISCORD_TOKEN`, `SUPABASE_`, and `GUILD_ID`.
- **Cron**: The bot handles the Sunday Midnight IST shuffle automatically via `node-cron`.

---

## Environment Variables

### Bot (`/bot/.env`)
- `DISCORD_TOKEN`
- `SUPABASE_URL`
- `SUPABASE_ANON_KEY`
- `GUILD_ID`
- `APP_URL` (Web app URL)

### Web (`/web/.env.local`)
- `NEXT_PUBLIC_SUPABASE_URL`
- `NEXT_PUBLIC_SUPABASE_ANON_KEY`
- `NEXT_PUBLIC_BOT_API_URL`
- `NEXT_PUBLIC_GUILD_ID`
- `DISCORD_CLIENT_ID`
- `DISCORD_CLIENT_SECRET`
- `NEXTAUTH_SECRET`
- `NEXTAUTH_URL`
