import React from "react";
import "./UserMessage.css";

const UserMessage = ({ message }) => {
  return (
    <div className="UserBubble">
      {message}
    </div>
  );
};

export default UserMessage;
