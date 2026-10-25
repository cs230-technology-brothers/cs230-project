import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { describe, expect, it } from "vitest";
import { ThemeSwitch } from "./ThemeSwitch";
import { THEME_KEY } from "./theme";

describe("theme switch", () => {
  it("writes the choice to storage and the attributes the CSS keys on, and System removes the key", async () => {
    const { container } = render(<ThemeSwitch />);
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(screen.getByLabelText("Light"));
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
    expect(document.documentElement).toHaveAttribute("data-theme-pref", "light");

    await userEvent.click(screen.getByLabelText("Dark"));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");

    await userEvent.click(screen.getByLabelText(/System/));
    expect(localStorage.getItem(THEME_KEY)).toBeNull();
    expect(document.documentElement).toHaveAttribute("data-theme-pref", "system");
  });
});
