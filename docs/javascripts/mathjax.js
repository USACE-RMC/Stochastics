// MathJax configuration for the pymdownx.arithmatex generic output: the extension wraps display math in
// \[...\] and inline math in \(...\) inside elements of class "arithmatex", and MathJax typesets only those.
// document$ is the Material theme's page observable, so the math is typeset again after instant navigation.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
