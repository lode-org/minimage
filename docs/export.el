;; Export docs/orgmode/*.org to website/ (ox-html).
;; Usage: emacs --batch -l docs/export.el
(require 'ox-html)

;; Org draws anchor ids from the PRNG, so every export rewrites them and
;; the tracked HTML churns. Derive them from the heading path instead.
;; A heading with a CUSTOM_ID property keeps that id.
(defvar minimage--export-datum nil
  "Element or object whose reference `org-export-get-reference' is building.")

(defun minimage--datum-key (datum)
  "Return a string that identifies DATUM independently of the PRNG."
  (if (eq (org-element-type datum) 'headline)
      (let (titles)
        (while datum
          (when (eq (org-element-type datum) 'headline)
            (push (org-element-property :raw-value datum) titles))
          (setq datum (org-element-property :parent datum)))
        (mapconcat #'identity titles "/"))
    (format "%s@%s" (org-element-type datum)
            (org-element-property :begin datum))))

(define-advice org-export-get-reference
    (:around (fn datum info) minimage-stable-id)
  (let ((minimage--export-datum datum))
    (funcall fn datum info)))

(define-advice org-export-new-reference
    (:around (fn references) minimage-stable-id)
  (if (null minimage--export-datum)
      (funcall fn references)
    (let ((new (string-to-number
                (substring (secure-hash 'sha1 (minimage--datum-key
                                               minimage--export-datum))
                           0 7)
                16)))
      (while (rassq new references)
        (setq new (% (1+ new) #x10000000)))
      new)))

;; Org 9.7 stores the blank line after a headline or section on that
;; element's last child. Org 9.6 stores it on the headline or section.
;; ox-html keeps a parent's :post-blank as a blank line between sections
;; and drops a child's :post-blank when it normalizes the section body.
;; Emacs 30.2 (Org 9.7.11) therefore drops the blank lines Emacs 29.3
;; (Org 9.6.15) keeps. The tracked HTML follows the blank lines in the
;; Org source. No export option chooses which element owns the blank, so
;; lift it onto the parent before HTML export. Both versions then match.
(defun minimage-normalize-section-gap (tree _backend _info)
  "Pin the blank line between sections on the parent element."
  (minimage--lift-post-blank tree)
  tree)

(defun minimage--lift-post-blank (elem)
  "Move a trailing :post-blank from the last child of ELEM onto ELEM."
  (dolist (child (org-element-contents elem))
    (minimage--lift-post-blank child))
  (when (memq (org-element-type elem) '(headline section))
    (let ((last (car (last (org-element-contents elem)))))
      (when (and last
                 (> (or (org-element-property :post-blank last) 0) 0)
                 (= (or (org-element-property :post-blank elem) 0) 0))
        (org-element-put-property elem :post-blank
                                  (org-element-property :post-blank last))
        (org-element-put-property last :post-blank 0)))))

;; Org 9.8 puts the body of a source block into a code element inside the
;; pre element, Org 9.7 does not. Write it for both, so that the tracked
;; HTML does not depend on the version of Emacs.
(defun minimage-src-block-code (text _backend _info)
  "Return TEXT with the body of its source block in a code element."
  (if (string-match-p "<pre class=\"src[^>]*><code" text)
      text
    (replace-regexp-in-string
     "</pre>" "</code></pre>"
     (replace-regexp-in-string "<pre class=\"src[^>]*>" "\\&<code>" text)
     nil t)))

(setq org-export-with-toc nil
      org-export-filter-src-block-functions '(minimage-src-block-code)
      org-html-prefer-user-labels t
      org-export-with-section-numbers nil
      org-export-with-author nil
      org-export-with-timestamps nil
      org-export-time-stamp-file nil
      org-export-with-sub-superscripts nil
      org-html-head-include-default-style nil
      org-html-head-include-scripts nil
      org-html-validation-link nil
      org-html-creator-string nil
      org-html-preamble nil
      org-html-postamble
      (concat
       "<div class=\"manual-services\" role=\"group\" aria-label=\"Reading, citations and statistics\">\n"
       "  <a href=\"https://antics.turtletech.us/share/a57ccbb2-701f-4e67-893a-ce4b56634af1\">\n"
       "    <img src=\"assets/badges/antics-badge.svg\" alt=\"Stats by Antics\" width=\"172\" height=\"36\" loading=\"lazy\" referrerpolicy=\"no-referrer\">\n"
       "  </a>\n"
       "  <a href=\"https://scimap.rgoswami.me/reports/minimage#adoption\">\n"
       "    <img src=\"assets/badges/meerkat-badge.svg\" alt=\"Tracked with Meerkat\" width=\"188\" height=\"36\" loading=\"lazy\" referrerpolicy=\"no-referrer\">\n"
       "  </a>\n"
       "  <a href=\"https://scimap.rgoswami.me/reports/minimage#citation\">\n"
       "    <img src=\"assets/badges/ookcite-badge.svg\" alt=\"Cite with OokCite\" width=\"172\" height=\"36\" loading=\"lazy\" referrerpolicy=\"no-referrer\">\n"
       "  </a>\n"
       "  <a href=\"https://snapper.turtletech.us/community/\">\n"
       "    <img src=\"assets/badges/snapper-badge.svg\" alt=\"Read with Snapper\" width=\"172\" height=\"36\" loading=\"lazy\" referrerpolicy=\"no-referrer\">\n"
       "  </a>\n"
       "  <button type=\"button\" class=\"sembr-toggle\" aria-pressed=\"false\">\n"
       "    One sentence per line <span class=\"sembr-state\">off</span>\n"
       "  </button>\n"
       "  <a class=\"service-provider\" href=\"https://turtletech.us/\">TurtleTech ehf</a>\n"
       "</div>\n")
      org-html-doctype "html5"
      org-html-html5-fancy t
      org-html-htmlize-output-type nil
      org-html-container-element "section"
      org-html-divs
      '((preamble "div" "preamble")
        (content "div" "content")
        (postamble "div" "postamble"))
      org-export-filter-parse-tree-functions
      (cons #'minimage-normalize-section-gap
            org-export-filter-parse-tree-functions)
      org-html-text-markup-alist
      '((bold . "<strong>%s</strong>")
        (code . "<code>%s</code>")
        (italic . "<em>%s</em>")
        (strike-through . "<del>%s</del>")
        (underline . "<span class=\"underline\">%s</span>")
        (verbatim . "<code>%s</code>")))

(let* ((this (file-name-directory (or load-file-name buffer-file-name)))
       (org-dir (expand-file-name "orgmode" this))
       (out-dir (expand-file-name "../website" this))
       (pages '("index.org" "getting-started.org" "tutorial.org"
                "howto.org" "explanation.org" "simd.org" "reference.org")))
  (unless (file-directory-p out-dir)
    (make-directory out-dir t))
  (dolist (page pages)
    (find-file (expand-file-name page org-dir))
    (org-html-export-as-html)
    (write-file (expand-file-name
                 (concat (file-name-sans-extension page) ".html")
                 out-dir))
    (kill-buffer)))
