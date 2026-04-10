"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useSession, signIn } from "next-auth/react";
import axios from "axios";
import { supabase } from "@/lib/supabase";

const INDUSTRIES = ["SaaS", "Fintech", "D2C", "EdTech", "AI/ML", "HealthTech", "Web3", "Climate", "Other"];

export default function OnboardingPage() {
  const { data: session, status } = useSession();
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [formData, setFormData] = useState({
    realName: "",
    email: "",
    location: "",
    linkedin: "",
    industry: "",
    roles: [] as string[],
    is_in_referral_network: true,
    // Role specific
    startupStage: "",
    ticketSize: "",
    challenges: "",
  });

  if (status === "loading") return <div className="flex h-screen items-center justify-center">Loading...</div>;
  if (status === "unauthenticated") {
    return (
      <div className="flex h-screen flex-col items-center justify-center gap-6 p-4 text-center text-white">
        <h1 className="text-4xl font-bold text-identity-turquoise">Welcome to Identity</h1>
        <p className="max-w-md text-gray-400">Authenticate with Discord to begin your onboarding and gain access to the community.</p>
        <button
          onClick={() => signIn("discord")}
          className="rounded-full bg-identity-teal px-8 py-3 font-semibold text-white transition-transform hover:scale-105"
        >
          Login with Discord
        </button>
      </div>
    );
  }

  const handleNext = () => setStep((s) => s + 1);
  const handleBack = () => setStep((s) => s - 1);

  const toggleRole = (role: string) => {
    setFormData(prev => ({
      ...prev,
      roles: prev.roles.includes(role)
        ? prev.roles.filter(r => r !== role)
        : [...prev.roles, role]
    }));
  };

  const submit = async () => {
    setLoading(true);
    try {
      // 1. Save to Supabase
      const { error } = await supabase.from('members').upsert({
        discord_id: session?.user?.id,
        ...formData,
        roles: formData.roles,
        updated_at: new Date().toISOString()
      }, { onConflict: 'discord_id' });

      if (error) throw error;

      // 2. Notify Bot
      await axios.post(`${process.env.NEXT_PUBLIC_BOT_API_URL}/complete-onboarding`, {
        userId: session?.user?.id,
        roles: formData.roles,
        guildId: process.env.NEXT_PUBLIC_GUILD_ID
      });

      setStep(99); // Success step
    } catch (e) {
      console.error(e);
      alert("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="flex min-h-screen items-center justify-center p-4 text-white">
      <div className="w-full max-w-2xl overflow-hidden rounded-2xl bg-slate-900 shadow-2xl ring-1 ring-white/10">
        <div className="h-2 bg-slate-800">
          <motion.div
            className="h-full bg-identity-turquoise"
            initial={{ width: 0 }}
            animate={{ width: `${(step / 3) * 100}%` }}
          />
        </div>

        <div className="p-8">
          <AnimatePresence mode="wait">
            {step === 0 && (
              <motion.div
                key="step0"
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -20 }}
                className="space-y-6"
              >
                <h2 className="text-3xl font-bold text-identity-lavender">The Basics</h2>
                <div className="grid gap-4">
                  <input
                    placeholder="Real Name"
                    className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise"
                    value={formData.realName}
                    onChange={e => setFormData({...formData, realName: e.target.value})}
                  />
                  <input
                    placeholder="Email"
                    className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise"
                    value={formData.email}
                    onChange={e => setFormData({...formData, email: e.target.value})}
                  />
                  <select
                    className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise appearance-none"
                    value={formData.industry}
                    onChange={e => setFormData({...formData, industry: e.target.value})}
                  >
                    <option value="" disabled className="bg-slate-900">Select Industry</option>
                    {INDUSTRIES.map(i => <option key={i} value={i} className="bg-slate-900">{i}</option>)}
                  </select>
                </div>
                <button
                  onClick={handleNext}
                  disabled={!formData.realName || !formData.email || !formData.industry}
                  className="w-full rounded-lg bg-identity-teal py-3 font-bold text-white shadow-lg shadow-identity-teal/20 transition-all hover:bg-identity-turquoise disabled:opacity-50"
                >
                  Continue
                </button>
              </motion.div>
            )}

            {step === 1 && (
              <motion.div
                key="step1"
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -20 }}
                className="space-y-6"
              >
                <h2 className="text-3xl font-bold text-identity-lavender">What brings you here?</h2>
                <div className="grid grid-cols-2 gap-3">
                  {['Entrepreneur', 'Investor', 'Freelancer', 'Sales/Marketing', 'Student'].map(role => (
                    <button
                      key={role}
                      onClick={() => toggleRole(role)}
                      className={`rounded-xl border p-4 text-left transition-all ${
                        formData.roles.includes(role)
                        ? 'border-identity-turquoise bg-identity-turquoise/10 text-identity-turquoise'
                        : 'border-white/10 hover:border-white/30'
                      }`}
                    >
                      {role}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-2 py-2">
                    <input
                        type="checkbox"
                        id="net"
                        checked={formData.is_in_referral_network}
                        onChange={e => setFormData({...formData, is_in_referral_network: e.target.checked})}
                        className="h-5 w-5 rounded accent-identity-turquoise"
                    />
                    <label htmlFor="net" className="text-gray-400 text-sm">Join the Weekly Referral Pod Network (Opt-in)</label>
                </div>
                <div className="flex gap-4">
                  <button onClick={handleBack} className="flex-1 rounded-lg border border-white/10 py-3 text-gray-400">Back</button>
                  <button
                    onClick={handleNext}
                    disabled={formData.roles.length === 0}
                    className="flex-none rounded-lg bg-identity-teal px-8 py-3 font-bold text-white hover:bg-identity-turquoise disabled:opacity-50"
                  >
                    Continue
                  </button>
                </div>
              </motion.div>
            )}

            {step === 2 && (
              <motion.div
                key="step2"
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -20 }}
                className="space-y-6"
              >
                <h2 className="text-3xl font-bold text-identity-lavender">Specifics</h2>
                <div className="grid gap-4">
                   {formData.roles.includes('Entrepreneur') && (
                     <input
                      placeholder="Startup Stage (e.g. Pre-seed)"
                      className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise"
                      value={formData.startupStage}
                      onChange={e => setFormData({...formData, startupStage: e.target.value})}
                    />
                   )}
                   {formData.roles.includes('Investor') && (
                     <input
                      placeholder="Average Ticket Size ($)"
                      className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise"
                      value={formData.ticketSize}
                      onChange={e => setFormData({...formData, ticketSize: e.target.value})}
                    />
                   )}
                   <textarea
                    placeholder="Top 3 Business Challenges"
                    className="w-full rounded-lg border border-white/10 bg-white/5 p-3 outline-none focus:border-identity-turquoise"
                    rows={3}
                    value={formData.challenges}
                    onChange={e => setFormData({...formData, challenges: e.target.value})}
                  />
                </div>
                <div className="flex gap-4">
                  <button onClick={handleBack} className="flex-1 rounded-lg border border-white/10 py-3 text-gray-400">Back</button>
                  <button
                    onClick={submit}
                    disabled={loading}
                    className="flex-none rounded-lg bg-identity-teal px-8 py-3 font-bold text-white hover:bg-identity-turquoise disabled:opacity-50"
                  >
                    {loading ? "Completing..." : "Finish Onboarding"}
                  </button>
                </div>
              </motion.div>
            )}

            {step === 99 && (
              <motion.div
                key="step99"
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                className="text-center space-y-4"
              >
                <div className="mx-auto flex h-20 w-20 items-center justify-center rounded-full bg-identity-turquoise/20 text-identity-turquoise">
                  <svg className="h-10 w-10" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" />
                  </svg>
                </div>
                <h2 className="text-3xl font-bold text-identity-lavender">You're in!</h2>
                <p className="text-gray-400">Your profile is saved and your Discord roles have been updated. Head back to Discord to see the new channels.</p>
                <button
                  onClick={() => window.location.href = "discord://"}
                  className="rounded-lg bg-identity-teal px-8 py-3 font-bold text-white hover:bg-identity-turquoise"
                >
                  Back to Discord
                </button>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </main>
  );
}
