from rag_assistant.cleaning import clean_text, html_to_text, scrub_pii


def test_html_tags_scripts_and_nav_removed_code_preserved():
    html = "<html><head><title>T</title><script>x=1</script></head><body><nav>menu</nav><h1>Title</h1>" \
           "<p>Use <code>os.environ</code>.</p><pre>aws lambda list-functions</pre></body></html>"
    out = clean_text(html)
    assert "menu" not in out and "x=1" not in out and "<" not in out
    assert "`os.environ`" in out
    assert "```\naws lambda list-functions\n```" in out


def test_pii_is_scrubbed():
    out = scrub_pii("mail me at jane.doe@corp.com, key AKIAIOSFODNN7EXAMPLE, account 123456789012")
    assert "@" not in out and "AKIA" not in out and "123456789012" not in out
    assert "<EMAIL>" in out and "<AWS_ACCESS_KEY_ID>" in out and "<ACCOUNT_ID>" in out


def test_boilerplate_removed_and_whitespace_normalised():
    out = clean_text("Hello    world.\n\n\n\nCopyright © 2024 Corp. All rights reserved.")
    assert out == "Hello world."


def test_code_indentation_and_json_survive():
    text = 'Policy:\n```\n{\n    "Effect": "Allow",\n    "Action": "s3:GetObject"\n}\n```'
    assert '    "Effect": "Allow"' in clean_text(text)


def test_html_to_text_lists():
    assert "- one" in html_to_text("<ul><li>one</li><li>two</li></ul>")
