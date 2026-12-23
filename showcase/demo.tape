Output showcase/build/terminal.mp4
Set Shell "bash"
Set FontSize 20
Set Width 1280
Set Height 720
Set Padding 36
Set Theme "GitHub Dark"
Set TypingSpeed 40ms

Hide
Type "export PS1='$ '; clear"
Enter
Show
Type "# A public incident: which service broke first?"
Enter
Sleep 1s
Type `rca rank "$SHOWCASE_CASE" --top-k 3`
Enter
Sleep 8s
Type "# The same case with two rules that need no training"
Enter
Type `rca rank "$SHOWCASE_CASE" --top-k 3 --method nsigma`
Enter
Sleep 5s
Type `rca rank "$SHOWCASE_CASE" --top-k 3 --method baro`
Enter
Sleep 7s
