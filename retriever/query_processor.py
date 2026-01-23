"""
Query Processor

Extracts structured attributes from natural language fashion queries.
Parses colors, garments, scenes, styles, and color-garment pairs.
"""

import json
import re
from typing import Dict, List, Set, Tuple
from dataclasses import dataclass, asdict
import os


@dataclass
class QueryAttributes:
    """Structured representation of extracted query attributes."""
    query: str
    colors: List[str]
    garments: List[str]
    color_garment_pairs: List[Dict[str, str]]
    scenes: List[str]
    styles: List[str]
    confidence_scores: Dict[str, float]
    # Negative attributes (exclusions)
    excluded_colors: List[str]
    excluded_garments: List[str]
    excluded_color_garment_pairs: List[Dict[str, str]]
    excluded_scenes: List[str]
    excluded_styles: List[str]

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(asdict(self), indent=2)

    def save_to_file(self, filepath: str) -> None:
        """Save to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)


class FashionQueryProcessor:
    """Processes natural language queries to extract fashion attributes."""

    def __init__(self):
        # Initialize comprehensive vocabularies
        self._load_vocabularies()
        
        # Negative keywords for exclusion detection
        self.negative_keywords = [
            'not', 'no', 'without', 'except', 'excluding', 
            'avoid', 'minus', 'but not', 'other than', 'besides'
        ]

    def _load_vocabularies(self):
        """Load comprehensive fashion vocabularies."""

        # Extended color vocabulary with synonyms and modifiers
        self.color_vocabulary = {
            # Basic colors
            'red': ['red', 'crimson', 'scarlet', 'burgundy', 'maroon', 'cherry', 'ruby', 'coral', 'salmon'],
            'blue': ['blue', 'navy', 'azure', 'cobalt', 'teal', 'sapphire', 'steel blue', 'sky blue'],
            'green': ['green', 'olive', 'emerald', 'lime', 'sage', 'mint', 'forest green'],
            'yellow': ['yellow', 'golden', 'lemon', 'amber', 'bright yellow', 'sunny', 'canary'],
            'black': ['black', 'charcoal', 'ebony', 'jet', 'midnight'],
            'white': ['white', 'ivory', 'cream', 'pearl', 'snow', 'off-white'],
            'gray': ['gray', 'grey', 'silver', 'slate', 'ash', 'graphite'],
            'brown': ['brown', 'tan', 'beige', 'khaki', 'coffee', 'chocolate', 'camel', 'taupe'],
            'pink': ['pink', 'rose', 'coral', 'salmon', 'blush', 'hot pink', 'fuchsia'],
            'purple': ['purple', 'violet', 'lavender', 'plum', 'mauve', 'eggplant'],
            'orange': ['orange', 'rust', 'copper', 'peach', 'apricot', 'tangerine'],

            # Neutral colors
            'neutral': ['neutral', 'nude', 'natural', 'earth tone', 'monotone'],
            'pastel': ['pastel', 'soft', 'light', 'pale', 'muted'],

            # Metallic colors
            'gold': ['gold', 'golden', 'metallic gold'],
            'silver': ['silver', 'metallic silver'],
            'bronze': ['bronze', 'copper']
        }

        # Comprehensive garment vocabulary
        self.garment_vocabulary = {
            # Tops
            'shirt': ['shirt', 't-shirt', 'tshirt', 'button-up', 'button down', 'polo', ' Henley'],
            'blouse': ['blouse', 'top', 'camisole', 'tank top', 'halter'],
            'sweater': ['sweater', 'cardigan', 'pullover', 'jumper', 'hoodie', 'sweatshirt'],
            'jacket': ['jacket', 'blazer', 'coat', 'bomber', 'leather jacket', 'denim jacket'],
            'coat': ['coat', 'trench coat', 'raincoat', 'overcoat', 'pea coat', 'parka'],

            # Bottoms
            'pants': ['pants', 'trousers', 'slacks', 'chinos', 'khakis'],
            'jeans': ['jeans', 'denim', 'blue jeans'],
            'shorts': ['shorts', 'short pants', 'bermuda shorts'],
            'skirt': ['skirt', 'mini skirt', 'maxi skirt', 'pencil skirt'],

            # Dresses
            'dress': ['dress', 'gown', 'frock', 'maxi dress', 'mini dress', 'midi dress'],

            # Shoes
            'shoes': ['shoes', 'sneakers', 'boots', 'heels', 'flats', 'sandals', 'loafers'],

            # Accessories
            'hat': ['hat', 'cap', 'beanie', 'fedora'],
            'scarf': ['scarf', 'shawl'],
            'tie': ['tie', 'necktie', 'bow tie'],
            'belt': ['belt'],
            'bag': ['bag', 'purse', 'handbag', 'backpack']
        }

        # Scene/setting vocabulary
        self.scene_vocabulary = {
            'office': ['office', 'work', 'business', 'corporate', 'professional'],
            'casual': ['casual', 'everyday', 'daily', 'weekend', 'relaxed'],
            'formal': ['formal', 'evening', 'cocktail', 'black tie', 'wedding'],
            'beach': ['beach', 'vacation', 'summer', 'coastal', 'tropical'],
            'city': ['city', 'urban', 'street', 'downtown', 'metropolitan'],
            'park': ['park', 'outdoor', 'nature', 'garden', 'picnic'],
            'home': ['home', 'house', 'indoor', 'living room', 'bedroom'],
            'party': ['party', 'club', 'night out', 'celebration'],
            'sports': ['sports', 'athletic', 'gym', 'workout', 'active'],
            'winter': ['winter', 'cold', 'snow', 'cozy', 'warm']
        }

        # Style vocabulary
        self.style_vocabulary = {
            'casual': ['casual', 'relaxed', 'comfortable', 'laid back', 'easy going'],
            'formal': ['formal', 'elegant', 'sophisticated', 'refined', 'polished'],
            'business': ['business', 'professional', 'corporate', 'office', 'work'],
            'bohemian': ['bohemian', 'boho', 'artsy', 'eclectic', 'free spirited'],
            'minimalist': ['minimalist', 'simple', 'clean', 'streamlined', 'uncluttered'],
            'vintage': ['vintage', 'retro', 'classic', 'timeless', 'old fashioned'],
            'modern': ['modern', 'contemporary', 'current', 'trendy', 'fashion forward'],
            'athletic': ['athletic', 'sporty', 'active', 'performance', 'gym'],
            'romantic': ['romantic', 'feminine', 'soft', 'delicate', 'flowy'],
            'edgy': ['edgy', 'bold', 'dramatic', 'statement', 'avant garde']
        }

    def process_query(self, query: str) -> QueryAttributes:
        """
        Process a natural language query and extract structured attributes.

        Args:
            query: Natural language fashion query

        Returns:
            QueryAttributes object with extracted information (including exclusions)
        """
        query_lower = query.lower().strip()

        # Split query into positive and negative sections
        positive_section, negative_sections = self._detect_negative_sections(query_lower)

        # Extract positive attributes from positive section
        colors = self._extract_colors(positive_section)
        garments = self._extract_garments(positive_section)
        scenes = self._extract_scenes(positive_section)
        styles = self._extract_styles(positive_section)
        color_garment_pairs = self._extract_color_garment_pairs(positive_section)

        # Extract negative attributes from negative sections
        excluded_colors = self._extract_excluded_colors(negative_sections)
        excluded_garments = self._extract_excluded_garments(negative_sections)
        excluded_scenes = self._extract_excluded_scenes(negative_sections)
        excluded_styles = self._extract_excluded_styles(negative_sections)
        excluded_color_garment_pairs = self._extract_excluded_color_garment_pairs(negative_sections)

        # Remove conflicts: if something appears in both positive and negative, prioritize negative (exclusion)
        colors = [c for c in colors if c not in excluded_colors]
        garments = [g for g in garments if g not in excluded_garments]
        scenes = [s for s in scenes if s not in excluded_scenes]
        styles = [s for s in styles if s not in excluded_styles]

        # Calculate confidence scores
        confidence_scores = self._calculate_confidence_scores(
            query_lower, colors, garments, color_garment_pairs, scenes, styles
        )

        return QueryAttributes(
            query=query,
            colors=colors or [],
            garments=garments or [],
            color_garment_pairs=color_garment_pairs or [],
            scenes=scenes or [],
            styles=styles or [],
            confidence_scores=confidence_scores,
            excluded_colors=excluded_colors or [],
            excluded_garments=excluded_garments or [],
            excluded_color_garment_pairs=excluded_color_garment_pairs or [],
            excluded_scenes=excluded_scenes or [],
            excluded_styles=excluded_styles or []
        )

    def _extract_colors(self, query: str) -> List[str]:
        """Extract color mentions from query."""
        found_colors = []

        for base_color, synonyms in self.color_vocabulary.items():
            for synonym in synonyms:
                # Check for exact matches and compound matches (e.g., "bright red")
                if re.search(r'\b' + re.escape(synonym) + r'\b', query):
                    if base_color not in found_colors:
                        found_colors.append(base_color)
                    break

        return found_colors

    def _extract_garments(self, query: str) -> List[str]:
        """Extract garment mentions from query."""
        found_garments = []

        for base_garment, synonyms in self.garment_vocabulary.items():
            for synonym in synonyms:
                if re.search(r'\b' + re.escape(synonym) + r'\b', query):
                    if base_garment not in found_garments:
                        found_garments.append(base_garment)
                    break

        return found_garments

    def _extract_scenes(self, query: str) -> List[str]:
        """Extract scene/setting mentions from query."""
        found_scenes = []

        for base_scene, synonyms in self.scene_vocabulary.items():
            for synonym in synonyms:
                if re.search(r'\b' + re.escape(synonym) + r'\b', query):
                    if base_scene not in found_scenes:
                        found_scenes.append(base_scene)
                    break

        return found_scenes

    def _extract_styles(self, query: str) -> List[str]:
        """Extract style mentions from query."""
        found_styles = []

        for base_style, synonyms in self.style_vocabulary.items():
            for synonym in synonyms:
                if re.search(r'\b' + re.escape(synonym) + r'\b', query):
                    if base_style not in found_styles:
                        found_styles.append(base_style)
                    break

        return found_styles

    def _extract_color_garment_pairs(self, query: str) -> List[Dict[str, str]]:
        """
        Extract specific color-garment combinations from query.
        Examples: "red dress", "blue jeans", "black jacket"
        """
        pairs = []

        # Split query into potential phrases
        words = query.split()

        # Look for adjacent color-garment pairs
        for i in range(len(words) - 1):
            potential_color = words[i]
            potential_garment = words[i + 1]

            # Check if this forms a valid color-garment pair
            color_match = None
            garment_match = None

            # Find matching color
            for base_color, synonyms in self.color_vocabulary.items():
                if potential_color in synonyms:
                    color_match = base_color
                    break

            # Find matching garment
            for base_garment, synonyms in self.garment_vocabulary.items():
                if potential_garment in synonyms:
                    garment_match = base_garment
                    break

            if color_match and garment_match:
                pairs.append({
                    'color': color_match,
                    'garment': garment_match,
                    'phrase': f"{potential_color} {potential_garment}"
                })

        # Remove duplicates
        unique_pairs = []
        seen = set()
        for pair in pairs:
            pair_key = (pair['color'], pair['garment'])
            if pair_key not in seen:
                unique_pairs.append(pair)
                seen.add(pair_key)

        return unique_pairs

    def _calculate_confidence_scores(self, query: str, colors: List[str],
                                   garments: List[str], pairs: List[Dict[str, str]],
                                   scenes: List[str], styles: List[str]) -> Dict[str, float]:
        """Calculate confidence scores for extracted attributes."""

        scores = {}

        # Color confidence based on specificity and matches
        if colors:
            # Higher confidence if multiple colors or specific colors mentioned
            color_confidence = min(0.9, 0.5 + (len(colors) * 0.1))
            # Boost if colors appear in pairs
            if pairs:
                color_confidence = min(0.95, color_confidence + 0.1)
            scores['colors'] = color_confidence
        else:
            scores['colors'] = 0.0

        # Garment confidence
        if garments:
            garment_confidence = min(0.9, 0.6 + (len(garments) * 0.1))
            if pairs:
                garment_confidence = min(0.95, garment_confidence + 0.1)
            scores['garments'] = garment_confidence
        else:
            scores['garments'] = 0.0

        # Pairs confidence (highest priority)
        if pairs:
            scores['color_garment_pairs'] = min(0.95, 0.8 + (len(pairs) * 0.05))
        else:
            scores['color_garment_pairs'] = 0.0

        # Scene confidence
        if scenes:
            scores['scenes'] = min(0.8, 0.6 + (len(scenes) * 0.1))
        else:
            scores['scenes'] = 0.0

        # Style confidence
        if styles:
            scores['styles'] = min(0.8, 0.6 + (len(styles) * 0.1))
        else:
            scores['styles'] = 0.0

        return scores

    def _detect_negative_sections(self, query: str) -> Tuple[str, List[str]]:
        """
        Detect negative keywords and split query into positive and negative sections.
        
        Args:
            query: Lowercase query string
            
        Returns:
            Tuple of (positive_section, list_of_negative_sections)
        """
        # Find all negative keyword positions
        negative_positions = []
        for keyword in self.negative_keywords:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(keyword) + r'\b'
            for match in re.finditer(pattern, query, re.IGNORECASE):
                negative_positions.append((match.start(), match.end(), keyword))
        
        if not negative_positions:
            # No negative keywords found, entire query is positive
            return query, []
        
        # Sort by position
        negative_positions.sort(key=lambda x: x[0])
        
        # Split query
        positive_parts = []
        negative_sections = []
        
        last_end = 0
        for idx, (start, end, keyword) in enumerate(negative_positions):
            # Add positive part before this negative keyword
            positive_part = query[last_end:start].strip()
            if positive_part:
                positive_parts.append(positive_part)
            
            # Extract negative section (from keyword to next keyword or end)
            next_start = len(query)
            if idx < len(negative_positions) - 1:
                next_start = negative_positions[idx + 1][0]
            
            negative_section = query[end:next_start].strip()
            if negative_section:
                # Remove the negative keyword itself from the section
                negative_section = re.sub(r'\b' + re.escape(keyword) + r'\b', '', negative_section, flags=re.IGNORECASE).strip()
                if negative_section:
                    negative_sections.append(negative_section)
            
            last_end = next_start
        
        # Add remaining positive part
        if last_end < len(query):
            positive_part = query[last_end:].strip()
            if positive_part:
                positive_parts.append(positive_part)
        
        # Combine positive parts
        positive_section = ' '.join(positive_parts) if positive_parts else query
        
        return positive_section, negative_sections

    def _extract_excluded_colors(self, negative_sections: List[str]) -> List[str]:
        """Extract excluded colors from negative sections."""
        excluded_colors = []
        for section in negative_sections:
            found_colors = self._extract_colors(section)
            excluded_colors.extend(found_colors)
        # Remove duplicates while preserving order
        return list(dict.fromkeys(excluded_colors))

    def _extract_excluded_garments(self, negative_sections: List[str]) -> List[str]:
        """Extract excluded garments from negative sections."""
        excluded_garments = []
        for section in negative_sections:
            found_garments = self._extract_garments(section)
            excluded_garments.extend(found_garments)
        # Remove duplicates while preserving order
        return list(dict.fromkeys(excluded_garments))

    def _extract_excluded_scenes(self, negative_sections: List[str]) -> List[str]:
        """Extract excluded scenes from negative sections."""
        excluded_scenes = []
        for section in negative_sections:
            found_scenes = self._extract_scenes(section)
            excluded_scenes.extend(found_scenes)
        # Remove duplicates while preserving order
        return list(dict.fromkeys(excluded_scenes))

    def _extract_excluded_styles(self, negative_sections: List[str]) -> List[str]:
        """Extract excluded styles from negative sections."""
        excluded_styles = []
        for section in negative_sections:
            found_styles = self._extract_styles(section)
            excluded_styles.extend(found_styles)
        # Remove duplicates while preserving order
        return list(dict.fromkeys(excluded_styles))

    def _extract_excluded_color_garment_pairs(self, negative_sections: List[str]) -> List[Dict[str, str]]:
        """Extract excluded color-garment pairs from negative sections."""
        excluded_pairs = []
        for section in negative_sections:
            found_pairs = self._extract_color_garment_pairs(section)
            excluded_pairs.extend(found_pairs)
        # Remove duplicates
        unique_pairs = []
        seen = set()
        for pair in excluded_pairs:
            pair_key = (pair['color'], pair['garment'])
            if pair_key not in seen:
                unique_pairs.append(pair)
                seen.add(pair_key)
        return unique_pairs


# Global instance
_query_processor = None

def get_query_processor() -> FashionQueryProcessor:
    """Get global query processor instance."""
    global _query_processor
    if _query_processor is None:
        _query_processor = FashionQueryProcessor()
    return _query_processor

def process_fashion_query(query: str) -> QueryAttributes:
    """
    Convenience function to process a fashion query.

    Args:
        query: Natural language fashion query

    Returns:
        Structured query attributes
    """
    processor = get_query_processor()
    return processor.process_query(query)

def save_query_attributes(query: str, output_dir: str = "data/queries") -> str:
    """
    Process a query and save the extracted attributes to JSON file.

    Args:
        query: Natural language fashion query
        output_dir: Directory to save query attributes

    Returns:
        Path to saved JSON file
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Process query
    attributes = process_fashion_query(query)

    # Generate filename from query (sanitize)
    safe_query = re.sub(r'[^\w\s-]', '', query.lower())
    safe_query = re.sub(r'\s+', '_', safe_query)[:50]  # Limit length
    filename = f"query_{safe_query}.json"
    filepath = os.path.join(output_dir, filename)

    # Save to file
    attributes.save_to_file(filepath)

    print(f"✅ Query attributes saved to: {filepath}")
    return filepath


if __name__ == "__main__":
    # Test the query processor
    test_queries = [
        "red dress for office party",
        "casual blue jeans and white shirt",
        "black leather jacket with tan pants",
        "elegant evening gown in gold",
        "comfortable sneakers for city walking",
        # Test negative filtering
        "red dress not formal",
        "blue shirt no tie",
        "casual outfit without jeans",
        "black shoes not heels",
        "red or blue dress not formal not casual"
    ]

    for query in test_queries:
        print(f"\n🔍 Processing: '{query}'")
        attributes = process_fashion_query(query)
        print(attributes.to_json())
        
        # Show exclusions if any
        if any([attributes.excluded_colors, attributes.excluded_garments, 
                attributes.excluded_scenes, attributes.excluded_styles]):
            print(f"\n   🚫 Exclusions detected:")
            if attributes.excluded_colors:
                print(f"      Colors: {attributes.excluded_colors}")
            if attributes.excluded_garments:
                print(f"      Garments: {attributes.excluded_garments}")
            if attributes.excluded_scenes:
                print(f"      Scenes: {attributes.excluded_scenes}")
            if attributes.excluded_styles:
                print(f"      Styles: {attributes.excluded_styles}")
            if attributes.excluded_color_garment_pairs:
                print(f"      Color-Garment Pairs: {attributes.excluded_color_garment_pairs}")
