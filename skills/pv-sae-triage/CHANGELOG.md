# Changelog

## 0.2.0

- **Fixed:** When a filed case got worse and later became fatal or life-threatening, the 7 days started at the first update. They now start at the report that brings the fatal or life-threatening news. The earlier of the two deadlines applies.
- **Changed:** Cases closed as `closed_non_investigational` now set `manual_review_required = True`. Before, only a review note asked for this check.
- **Changed:** The skill no longer says that hand-written code gets these rules wrong. In our tests, Genie Code applied them correctly once it had them in writing.
- **Updated:** The FDA reference is now the December 2025 guidance, which replaced the 2012 one.

## 0.1.0

- First version.
