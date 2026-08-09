import { useState } from "react";
import Home from "./pages/Home";
import ModeSelect from "./pages/ModeSelect";
import Practice from "./pages/Practice";
import Challenge from "./pages/Challenge";
import Reference from "./pages/Reference";

/**
 * Real app shell: Home -> mode select -> Practice/Challenge. Plain
 * state-based navigation (no router library) — same lightweight approach
 * main.tsx already uses for the dev-only /record route.
 *
 * "reference" is a standalone screen reached only from Home (for a judge
 * browsing cold, before starting a session). Practice mode shows the same
 * chart content as an in-place modal instead — see Practice.tsx — so
 * opening it there doesn't tear down the live camera/prediction session.
 */

type Screen = "home" | "mode-select" | "practice" | "challenge" | "reference";

function App() {
  const [screen, setScreen] = useState<Screen>("home");

  switch (screen) {
    case "home":
      return (
        <Home
          onStart={() => setScreen("mode-select")}
          onViewReference={() => setScreen("reference")}
        />
      );
    case "reference":
      return <Reference onBack={() => setScreen("home")} />;
    case "mode-select":
      return (
        <ModeSelect
          onSelectPractice={() => setScreen("practice")}
          onSelectChallenge={() => setScreen("challenge")}
          onBack={() => setScreen("home")}
        />
      );
    case "practice":
      return <Practice onBack={() => setScreen("mode-select")} />;
    case "challenge":
      return <Challenge onBack={() => setScreen("mode-select")} />;
  }
}

export default App;