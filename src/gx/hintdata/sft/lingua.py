from lingua import Language, LanguageDetectorBuilder


class Lingua:
    def __init__(self) -> None:
        self.detector = LanguageDetectorBuilder.from_all_languages().build()

    def vietnamese(self, text: str, threshold: float) -> bool:
        if self.detector.detect_language_of(text) != Language.VIETNAMESE:
            return False
        confidence = self.detector.compute_language_confidence(text, Language.VIETNAMESE)
        return confidence >= threshold
