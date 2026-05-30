#!/bin/sh

for svg in "$@"
do
	if [[ "$svg" == *".svg" ]]; then
		inkscape -D "$svg" -o "${svg%.svg}.pdf" --export-latex
	else
		echo "$svg is not an svg"
	fi
done

