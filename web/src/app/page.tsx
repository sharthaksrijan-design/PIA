import Link from "next/link";

export default function Home() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center p-24 bg-identity-dark text-white">
      <div className="z-10 max-w-5xl w-full items-center justify-between font-mono text-sm lg:flex">
        <h1 className="text-6xl font-bold text-identity-turquoise tracking-tighter">
          Identity<span className="text-identity-lavender">.</span>
        </h1>
      </div>

      <div className="relative flex place-items-center mt-20">
        <div className="text-center space-y-6">
          <p className="text-2xl text-identity-lavender/80">The bridge between ambition and execution.</p>
          <div className="flex gap-4 justify-center">
            <Link
              href="/onboarding"
              className="px-8 py-4 bg-identity-teal rounded-full font-bold text-xl hover:bg-identity-turquoise transition-colors shadow-lg shadow-identity-teal/20"
            >
              Get Started
            </Link>
          </div>
        </div>
      </div>
    </main>
  );
}
