# Component Installation Report

This report tracks any errors and retry attempts during the installation of components from `neobrutalism.dev`.

| Slug | First Error | Retry / Manual Status | Notes |
|------|-------------|-----------------------|-------|
| `data-table` | `The item at https://neobrutalism.dev/r/data-table.json was not found.` | Installed manually | 404 in registry. Fetched source from https://www.neobrutalism.dev/docs/data-table and created `src/components/ui/data-table.jsx` without TypeScript annotations using `@tanstack/react-table`. |
