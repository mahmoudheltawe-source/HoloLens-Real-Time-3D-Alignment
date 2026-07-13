using UnityEngine;
using TMPro;

/*
This file wraps a TextMeshPro text component used by detection markers.
Other scripts call SetText when they need to show a label, confidence value, or debug text.
*/
public class DetectionLabel : MonoBehaviour
{
    // TextMeshPro target that receives the visible label text in the scene.
    [SerializeField] private TMP_Text text;

    // Update the label text when a detection or placement script supplies a new string.
    public void SetText(string s)
    {
        if (text != null) text.text = s;
    }
}
