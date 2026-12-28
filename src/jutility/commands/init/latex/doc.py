import os
from jutility import cli
from jutility.commands.command import Command
from jutility.commands.init.from_dict import init_from_dict

class Doc(Command):
    def run(
        self,
        dir_name:   str,
        force:      bool,
    ):
        main_tex_path   = os.path.join(dir_name, "main.tex")
        references_path = os.path.join(dir_name, "references.bib")
        graphics_path   = os.path.relpath(".", dir_name)
        main_tex_content = MAIN_TEX.replace("$GRAPHICSPATH$", graphics_path)

        path_contents_dict = {
            main_tex_path: main_tex_content,
            references_path: "",
        }
        init_from_dict(path_contents_dict, force)

    @classmethod
    def get_cli_args(cls) -> list[cli.Arg]:
        return [
            cli.PositionalArg(
                "dir_name",
                default="doc/notes",
                nargs="?",
                metavar="dir_name",
            ),
            cli.Arg("force", action="store_true"),
        ]

MAIN_TEX = """\\documentclass[12pt]{article}

\\usepackage[backref=page]{hyperref}
\\usepackage{geometry}
\\usepackage{amsmath}
\\usepackage{amsfonts}
\\usepackage{subcaption}
\\usepackage{multirow}
\\usepackage{parskip}
\\usepackage{xcolor}
\\usepackage{graphicx}
\\usepackage{breakcites}
\\usepackage{tikz}

\\geometry{a4paper, margin=1in}
\\graphicspath{{$GRAPHICSPATH$}}
\\usetikzlibrary{arrows.meta}
\\hbadness 10000
\\vbadness 10000
\\hfuzz 100pt
\\vfuzz 100pt
\\hyphenpenalty 10000
\\exhyphenpenalty 10000
\\tolerance 10000
\\clubpenalty 10000
\\widowpenalty 10000
\\emergencystretch 1em
\\setlength{\\jot}{0.8em}
\\allowdisplaybreaks

\\begin{document}

\\setlength{\\baselineskip}{1.5em}

\\begin{center}
    \\LARGE
    \\setlength{\\baselineskip}{1.5em}
    \\textbf{Document Title \\\\ That Spans Multiple Lines} \\\\
    \\normalsize
    \\vspace{1em}
    Jake Levi $\\cdot$ \\today
\\end{center}

\\begin{abstract}
Very abstract.
\\end{abstract}

\\section{Introduction}

...

% \\bibliographystyle{apalike}
% \\bibliography{references}

\\appendix

\\section{Additional results}

\\end{document}
"""
