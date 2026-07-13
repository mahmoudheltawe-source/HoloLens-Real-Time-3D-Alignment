using UnityEngine;
using System;

[Serializable] public class XYZ { public float x; public float y; public float z; }

public class OutlineDrawer : MonoBehaviour
{
    public LineRenderer line;

    public void DrawWorld(XYZ[] pts)
    {
        if (line == null || pts == null || pts.Length < 2) return;

        line.useWorldSpace = true;
        line.positionCount = pts.Length + 1;

        for (int i = 0; i < pts.Length; i++)
            line.SetPosition(i, new Vector3(pts[i].x, pts[i].y, pts[i].z));

        // close the loop
        line.SetPosition(pts.Length, new Vector3(pts[0].x, pts[0].y, pts[0].z));
    }
}
