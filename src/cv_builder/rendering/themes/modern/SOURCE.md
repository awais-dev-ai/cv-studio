# Theme source

- Repository: https://github.com/awesome-resume-templates/html-resume-templates
- Commit: `0463aacfcff3f1ab834fedd3b6bd59a2a2ab2735`
- Upstream path: `templates/02-modern-sidebar/`
- License: MIT (see `LICENSE` in this folder)

## Local changes

- `index.html` converted to a Jinja2 template (`template.html`) driven by the
  JSON Resume view model; instructional HTML comments and placeholder resume
  content removed.
- The stylesheet is embedded at render time instead of linked, so the preview
  and the PDF share one self-contained document.
- `style.css` keeps the upstream design and adds:
  - a print layout that keeps the sidebar beside the main column on A4;
  - styles for project locations and plain custom sections.
