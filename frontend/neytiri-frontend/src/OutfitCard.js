import React from "react";
import "./OutfitCard.css";

const OutfitCard = ({ outfit, id }) => {
  const [imgSrc, setImgSrc] = React.useState(null);

  const getFullUrl = (url, prefix = "https://assets.myntassets.com/v1/images/style/properties/") => {
    if (!url || url === "" || url === "none") return null;
    if (url.startsWith("http")) return url.replace("http://", "https://");
    const isImagePrefix = prefix.includes("assets.myntassets.com");
    if (isImagePrefix && url.includes("/") && !url.includes("v1/images/style/properties")) {
      return `https://assets.myntassets.com/${url.startsWith("/") ? url.substring(1) : url}`;
    }
    const cleanUrl = url.startsWith("/") ? url.substring(1) : url;
    return `${prefix}${cleanUrl}`;
  };

  const productUrl = outfit && outfit.landing_page_url 
    ? (outfit.landing_page_url.startsWith("http") 
        ? outfit.landing_page_url 
        : `https://www.myntra.com/${outfit.landing_page_url.startsWith("/") ? outfit.landing_page_url.substring(1) : outfit.landing_page_url}`)
    : "#";

  const localImageUrl = outfit && outfit.id ? `http://localhost:8122/images/${outfit.id}.jpg` : null;
  const remoteImageUrl = outfit ? getFullUrl(outfit.style_image) : null;
  const placeholderUrl = "https://placehold.co/200x300/22222e/6b6b80?text=No+Image";

  React.useEffect(() => {
    if (outfit) {
      // Start with local, fallback to remote via handleImageError
      setImgSrc(localImageUrl || remoteImageUrl || placeholderUrl);
    }
  }, [outfit, localImageUrl, remoteImageUrl]);

  const handleImageError = () => {
    if (imgSrc === localImageUrl) {
      if (remoteImageUrl) {
        setImgSrc(remoteImageUrl);
      } else {
        setImgSrc(placeholderUrl);
      }
    } else if (imgSrc !== placeholderUrl) {
      setImgSrc(placeholderUrl);
    }
  };

  if (!outfit || Object.keys(outfit).length === 0) return null;

  return (
    <a href={productUrl} target="_blank" rel="noopener noreferrer" className="CardLink">
      <div className="CardWrapper">
        <div className="ImageContainer">
          <img
            src={imgSrc || placeholderUrl}
            alt={outfit.product_display_name || "Product"}
            className="CardImage"
            loading="lazy"
            onError={handleImageError}
          />
        </div>
        <div className="TextsHolder">
          <p className="ProductName">{outfit.product_display_name || "Unknown Product"}</p>
          <div className="MetaRow">
            {outfit.brand_name && outfit.brand_name !== "none" && (
              <span className="MetaBadge"><strong>Brand</strong> {outfit.brand_name}</span>
            )}
            {outfit.color && outfit.color !== "none" && (
              <span className="MetaBadge"><strong>Color</strong> {outfit.color}</span>
            )}
            {outfit.article_type && outfit.article_type !== "none" && (
              <span className="MetaBadge"><strong>Type</strong> {outfit.article_type}</span>
            )}
          </div>
        </div>
        <div className="ViewBtn">View Product →</div>
      </div>
    </a>
  );
};

export default OutfitCard;
