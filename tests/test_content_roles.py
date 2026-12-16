from app.content_roles import CHUNK_ROLE_CONTENT, CHUNK_ROLE_REFERENCE, classify_chunk_role, looks_like_reference_text


def test_reference_detection_keywords() -> None:
    text = "References\nSmith, J. (2020). Journal of Communication. doi: 10.1/abc"
    assert looks_like_reference_text(text) is True
    assert classify_chunk_role(text) == "reference"


def test_reference_detection_regular_content() -> None:
    text = "Henriksen et al. undersøger hvordan diskurser bevæger sig mellem mediearenaer."
    assert looks_like_reference_text(text) is False
    assert classify_chunk_role(text) == "content"


# A page that opens in the middle of a reference list has no heading to go by;
# its entries are all there is. OCR printed Guess & Lyons (2021) with a space
# inside every bracket, "( 2017)", and those pages were read as running text
# and turned up as sources for answers.
GUESS_P22 = (
    "Marwick, A., & Lewis, R. ( 2017). Media Manipulation and Disinformation Online . New York: Data & Society "
    "Research Institute. Munger, K. ( 2018). Temporal validity in online social science. https://q-aps.princeton.edu/ "
    "Narayanan, V., Kollanyi, B., Hajela, R., Barthwal, A., Marchal, N., & Howard, P. N. (n. d.). News and information "
    "over Facebook and WhatsApp during the Indian election campaign. Nyhan, B., & Reifler, J. ( 2010). When corrections "
    "fail: The persistence of political misperceptions. Political Behavior, 32(2), 303–330. Pennycook, G., & Rand, D. G. "
    "( 2019). Lazy, not biased. Cognition, 188, 39–50. Resende, G., Melo, P., Sousa, H., Messias, J., Vasconcelos, M., "
    "Almeida, J., & Benevenuto, F. ( 2019). (Mis)information dissemination in WhatsApp. In The World Wide Web Conference."
)


def test_a_list_page_opening_mid_list_with_spaced_years_is_a_reference_list():
    assert classify_chunk_role(GUESS_P22) == CHUNK_ROLE_REFERENCE


def test_running_text_full_of_citations_is_still_text():
    text = (
        "Fiercely negative affect now characterizes many partisans' attitudes toward members of the opposite party "
        "(Iyengar & Westwood, 2015), and this trend is visible across platforms ( Marwick & Lewis, 2017). Studies of "
        "disinformation have grown quickly (Guess et al., 2019; Allcott & Gentzkow, 2017; Vosoughi, Roy, & Aral, 2018), "
        "yet the evidence on effects remains thin, as Nyhan (2018) and Tucker et al. (2018) both note. " * 3
    )
    assert classify_chunk_role(text) == CHUNK_ROLE_CONTENT
