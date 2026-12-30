from jutility import util

def test_clean_string_empty_replacement():
    assert util.clean_string("a / b!", replacement="") == "ab"
    assert util.clean_string("!!!", replacement="") == ""
    assert util.clean_string("a_ / _b", replacement="") == "a__b"

def test_clean_string_collapses_repeated_replacements():
    assert util.clean_string("a / b!") == "a_b_"
    assert util.clean_string("a / b!", replacement="--") == "a--b--"

def test_has_whitespace():
    assert util.has_whitespace("  abc  def \n ghi  \n")
    assert util.has_whitespace("  abc")
    assert util.has_whitespace("abc  ")
    assert util.has_whitespace("ab c")
    assert util.has_whitespace("ab\nc")
    assert not util.has_whitespace("abc")

def test_remove_whitespace():
    s = "  abc  def \n ghi  \n"
    assert util.remove_whitespace(s) == "abcdefghi"

def test_strings_equal_except_whitespace():
    s = "  abc  def \n ghi  \n"
    b1 = util.strings_equal_except_whitespace(s, "ab\ncd\nef\ngh\ni")
    b2 = util.strings_equal_except_whitespace(s, "ab\ncd\nef\ngh")

    assert isinstance(b1, bool)
    assert b1
    assert isinstance(b2, bool)
    assert not b2

def test_list_to_hex():
    assert util.list_to_hex([0.0, 0.4563, 1.0]) == "0074ff"
    assert util.list_to_hex([0.7250, 0.0, 1.0]) == "b800ff"

def test_extract_all_substrings():
    s = "$(abcajksdha) asdj $(bnvmdfbm) sarbamb $((ithithtih)) tyyjhy"

    assert (
        util.extract_all_substrings(s, "$(", ")")
        == ['abcajksdha', 'bnvmdfbm', '(ithithtih']
    )
    assert (
        util.extract_all_substrings(s, "$((", "))")
        == ['ithithtih']
    )
    assert (
        util.extract_all_substrings(s, "$(((", ")))")
        == []
    )
