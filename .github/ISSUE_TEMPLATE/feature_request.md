---
name: Feature request
about: Suggest a new module or improvement
labels: enhancement
---

**Which module does this relate to?**

**What problem does it solve?**

**Proposed approach**
```

You create these as plain `.md` files inside that folder and GitHub picks them up automatically.

---

## `.qodo/` folder

This is not a standard GitHub or Python convention — it is created automatically by the **Qodo** VS Code extension (formerly CodiumAI), which is an AI code review and test generation tool. If you have that extension installed, it writes its configuration and agent state there.

You have two options:

**Option A — add it to `.gitignore`** (recommended if your team doesn't all use Qodo):
```
### add this line to your .gitignore
.qodo/
