import broom from "./broom.png";
import send from "./send.png";
import "./App.css";
import { useEffect, useRef, useState } from "react";
import OutfitCard from "./OutfitCard";
import UserMessage from "./UserMessage";
import LoadingSpinner from "./Loader/Loader";

const AI_GREETINGS = [
  "Great choice! Here's a curated outfit I've put together for you.",
  "Love the vibe you're going for! Check out these picks.",
  "I found some strong options that match your style.",
  "Here's what I'd recommend for this look.",
  "Excellent taste. Take a look at this outfit.",
];

const AI_CHANGE_MSGS = [
  "Got it. I've made the changes you asked for.",
  "Done. Here's your refreshed outfit.",
  "Updated. Take a look at the new combination.",
  "Here you go. I've swapped things around as requested.",
];

function getAiMessage(isFirstPrompt) {
  const pool = isFirstPrompt ? AI_GREETINGS : AI_CHANGE_MSGS;
  return pool[Math.floor(Math.random() * pool.length)];
}

function App() {
  const [outfitText, setOutfitText] = useState("");
  const [outfitTurns, setOutfitTurns] = useState(0);
  const [isSubmitDisabled, setIsSubmitDisabled] = useState(false);
  const [placeholderText, setPlaceholderText] = useState(
    "Say hi or ask for an outfit..."
  );
  const [chatLog, setChatLog] = useState([]);
  const messagesContainerRef = useRef(null);

  useEffect(() => {
    window.addEventListener("beforeunload", clearChat);
    return () => {
      window.removeEventListener("beforeunload", clearChat);
    };
  }, []);

  useEffect(() => {
    if (chatLog.length) {
      messagesContainerRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "end",
      });
    }
  }, [chatLog.length]);

  const clearChat = async () => {
    setChatLog([]);
    setOutfitText("");
    setIsSubmitDisabled(false);
    setOutfitTurns(0);
    setPlaceholderText("Say hi or ask for an outfit...");
    try {
      const response = await fetch("http://localhost:8122/reset_chat");
      if (!response.ok) {
        console.error("Error fetching data:", response.statusText);
      }
    } catch (error) {
      console.error("Error fetching data:", error);
    }
  };

  const handleSuggestionClick = (text) => {
    setOutfitText(text);
  };

  const handleSubmit = async (event) => {
    if (event) event.preventDefault();
    if (!outfitText.trim()) return;

    const currText = outfitText;
    setIsSubmitDisabled(true);
    setPlaceholderText("Thinking...");
    setOutfitText("");

    const loadingData = [
      { IsUser: true, UserPrompt: currText },
      { IsUser: false, IsLoading: true, OutFits: null, AiMessage: "" },
    ];
    setChatLog((prev) => [...prev, ...loadingData]);

    try {
      const response = await fetch("http://localhost:8122/get_outfit", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          credentials: "include",
        },
        body: JSON.stringify({ user_prompt: currText }),
      });

      if (!response.ok) {
        throw new Error(`Request failed with ${response.status}`);
      }

      const data = await response.json();
      const isOutfitResponse = data.response_type === "outfit";
      const nextOutfitTurns = isOutfitResponse ? outfitTurns + 1 : outfitTurns;
      const aiMsg =
        data.message ||
        (isOutfitResponse ? getAiMessage(nextOutfitTurns === 1) : "");

      setChatLog((prev) => {
        const newLog = [...prev];
        newLog.pop();
        newLog.push({
          IsUser: false,
          IsLoading: false,
          OutFits: isOutfitResponse ? data.outfit || [] : null,
          AiMessage: aiMsg,
        });
        return newLog;
      });

      setOutfitTurns(nextOutfitTurns);
      setPlaceholderText(
        isOutfitResponse
          ? "Ask me to change something or request a new outfit..."
          : "Say hi or ask for an outfit..."
      );
    } catch (error) {
      setChatLog((prev) => {
        const newLog = [...prev];
        newLog.pop();
        return newLog;
      });
      setPlaceholderText(
        "Connection failed. Make sure the server is running."
      );
      console.error("Error:", error);
    } finally {
      setIsSubmitDisabled(false);
    }
  };

  const handleTextAreaKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  };

  return (
    <div ref={messagesContainerRef} className="App">
      <div className="Header">
        <h1 className="WelcomeText">Neytiri</h1>
        <p className="HeaderSubtext">AI-Powered Outfit Generator</p>
      </div>

      <div className="Container">
        {chatLog.length === 0 && (
          <div className="EmptyState">
            <div className="EmptyIcon">*</div>
            <h2 className="EmptyTitle">What are you dressing for?</h2>
            <p className="EmptySubtitle">
              Say hello, ask a question, or tell me the occasion and vibe for
              the outfit you want.
            </p>
            <div className="SuggestionChips">
              <button
                className="SuggestionChip"
                onClick={() =>
                  handleSuggestionClick("Casual outfit for a weekend brunch")
                }
              >
                Weekend brunch
              </button>
              <button
                className="SuggestionChip"
                onClick={() =>
                  handleSuggestionClick("Formal outfit for a business meeting")
                }
              >
                Business meeting
              </button>
              <button
                className="SuggestionChip"
                onClick={() =>
                  handleSuggestionClick("Party outfit for a night out")
                }
              >
                Night out
              </button>
              <button
                className="SuggestionChip"
                onClick={() =>
                  handleSuggestionClick("Outfit for men for wedding")
                }
              >
                Wedding guest
              </button>
            </div>
          </div>
        )}

        {chatLog.map((Obj, index) => (
          <div key={index}>
            {Obj.IsUser ? (
              <div className="PrevSearchText">
                <UserMessage message={Obj.UserPrompt} />
              </div>
            ) : (
              <>
                {Obj.AiMessage && (
                  <div className="AiMessageRow">
                    <div className="AiAvatar">N</div>
                    <div className="AiMessageBubble">{Obj.AiMessage}</div>
                  </div>
                )}

                {Obj.IsLoading ? (
                  <div className="AiMessageRow">
                    <div className="AiAvatar">N</div>
                    <div className="Card2">
                      Thinking through that...
                      {isSubmitDisabled ? <LoadingSpinner /> : null}
                    </div>
                  </div>
                ) : Array.isArray(Obj.OutFits) && Obj.OutFits.length > 0 ? (
                  <div className="OutfitRow">
                    {Obj.OutFits.map((outfit, idx) => (
                      <div className="Card" key={idx}>
                        <OutfitCard outfit={outfit} id={idx} />
                      </div>
                    ))}
                  </div>
                ) : null}
              </>
            )}
          </div>
        ))}
      </div>

      <div className="QueryHolder">
        <button className="NewButton" onClick={clearChat}>
          <div className="IconBtn ClearBtn">
            <img src={broom} className="BroomImage" alt="Clear" />
          </div>
        </button>

        <form style={{ flex: 1, display: "flex" }} onSubmit={handleSubmit}>
          <div className="ChatContainer">
            <textarea
              className="PromptText"
              placeholder={placeholderText}
              value={outfitText}
              onChange={(event) => setOutfitText(event.target.value)}
              onKeyDown={handleTextAreaKeyDown}
              style={{ width: "100%", height: "auto" }}
              rows={1}
              disabled={isSubmitDisabled}
            />
          </div>
        </form>

        <button className="NewButton" onClick={handleSubmit}>
          <div className="IconBtn SendBtn">
            <img src={send} className="SendIcon" alt="Send" />
          </div>
        </button>
      </div>
    </div>
  );
}

export default App;
