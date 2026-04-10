-- Members table to store onboarding information
CREATE TABLE IF NOT EXISTS members (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    discord_id TEXT UNIQUE NOT NULL,
    real_name TEXT,
    email TEXT,
    location TEXT,
    linkedin TEXT,
    roles TEXT[], -- Array of roles selected: Entrepreneur, Investor, etc.
    industry TEXT, -- SaaS, Fintech, etc.
    startup_stage TEXT,
    ticket_size TEXT,
    skills TEXT,
    experience TEXT,
    challenges TEXT,

    -- Referral Network & Gamification
    trust_score INTEGER DEFAULT 0,
    deal_flow INTEGER DEFAULT 0,
    is_paused BOOLEAN DEFAULT FALSE,
    last_pitch_date TIMESTAMP WITH TIME ZONE,
    is_in_referral_network BOOLEAN DEFAULT FALSE,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Pods table to track weekly groups
CREATE TABLE IF NOT EXISTS pods (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    channel_id TEXT NOT NULL,
    week_id TEXT NOT NULL, -- e.g. "2024-W12"
    member_ids TEXT[] NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Referrals table to track vouches/deals
CREATE TABLE IF NOT EXISTS referrals (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    sender_discord_id TEXT NOT NULL,
    receiver_discord_id TEXT NOT NULL,
    pod_channel_id TEXT,
    description TEXT,
    status TEXT DEFAULT 'pending', -- pending, confirmed, denied
    deal_value INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    confirmed_at TIMESTAMP WITH TIME ZONE
);

-- Enable Row Level Security
ALTER TABLE members ENABLE ROW LEVEL SECURITY;
ALTER TABLE pods ENABLE ROW LEVEL SECURITY;
ALTER TABLE referrals ENABLE ROW LEVEL SECURITY;

-- Policies (Simplified for now)
CREATE POLICY "Public read for authenticated" ON members FOR SELECT TO authenticated USING (true);
CREATE POLICY "Upsert own record" ON members FOR ALL TO anon, authenticated USING (true) WITH CHECK (true);
CREATE POLICY "Pod visibility" ON pods FOR SELECT TO authenticated USING (true);
CREATE POLICY "Referral visibility" ON referrals FOR SELECT TO authenticated USING (true);
