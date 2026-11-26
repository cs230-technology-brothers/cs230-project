import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { describe, expect, it } from "vitest";
import { THEME_KEY } from "./theme";
import { ThemeChoice, ThemeToggle } from "./ThemeToggle";

const root = document.documentElement;

describe("theme toggle", () => {
  it("cycles System → Light → Dark → System, naming the current and next state", async () => {
    const { container } = render(<ThemeToggle />);
    expect(await axe(container)).toHaveNoViolations();

    // The test setup's matchMedia reports a dark system theme.
    const button = screen.getByRole("button", { name: "Theme: System (dark). Switch to Light." });
    await userEvent.click(button);
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(root).toHaveAttribute("data-theme", "light");
    expect(root).toHaveAttribute("data-theme-pref", "light");
    expect(button).toHaveAccessibleName("Theme: Light. Switch to Dark.");
    expect(screen.getByText("Theme set to Light.")).toBeInTheDocument();

    await userEvent.click(button);
    expect(root).toHaveAttribute("data-theme", "dark");
    expect(button).toHaveAccessibleName("Theme: Dark. Switch to System (dark).");

    await userEvent.click(button);
    expect(localStorage.getItem(THEME_KEY)).toBeNull();
    expect(root).toHaveAttribute("data-theme-pref", "system");
  });

  it("shows its tooltip on keyboard focus and hides it on Escape", async () => {
    render(<ThemeToggle />);
    await userEvent.tab();
    expect(screen.getByText("Switch to Light")).toBeVisible();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByText("Switch to Light")).not.toBeInTheDocument();
  });

  it("keeps the menu radios and the header button in sync", async () => {
    const { container } = render(
      <>
        <ThemeToggle />
        <ThemeChoice />
      </>,
    );
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(screen.getByRole("radio", { name: "Dark" }));
    expect(root).toHaveAttribute("data-theme", "dark");
    const button = screen.getByRole("button", { name: /^Theme: Dark\./ });

    await userEvent.click(button);
    expect(screen.getByRole("radio", { name: "System (dark)" })).toBeChecked();
  });
});
